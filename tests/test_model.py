import numpy as np
import pytest
import torch

from src.config import YOLIOConfig
from src.modules.audio import AudioPath
from src.modules.decode import frames_to_events, proposals_to_events
from src.modules.heads import FrameHead, ProposalHead, red_recurrence
from src.modules.loss import (
    LossWeights,
    YOLIOLoss,
    boundary_targets,
    dfl_bin_centers,
    dfl_loss,
    iou_1d,
)
from src.modules.model import YOLIO
from src.modules.query import (
    AnchorBank,
    OntologySmoother,
    QueryAdapter,
    VocabRefiner,
)
from src.utils.array_utils import median_filter_1d
from src.utils.tensor_utils import resample_time

B, T_FEAT, D, DQ, V = 2, 50, 16, 12, 5


def make(**kw) -> YOLIO:
    base = dict(feat_dim=D, query_dim=DQ, d_model=32, embed_dim=32, event_hidden=8)
    base.update(kw)
    return YOLIO(YOLIOConfig(**base)).eval()


def make_audio(**kw):
    base = dict(feat_dim=8, d_model=16, embed_dim=16, neck="gru", causal=True)
    base.update(kw)
    return AudioPath(YOLIOConfig(**base)).eval()


# --- model / heads -------------------------------------------------------------


@pytest.mark.parametrize("head", ["frame", "red", "event", "proposal"])
def test_forward_shapes_per_head(head):
    model = make(head=head)
    with torch.no_grad():
        out = model(torch.randn(B, T_FEAT, D), text=torch.randn(V, DQ))
    assert out["frame_logits"].shape == (B, T_FEAT, V)
    assert out["presence"].shape == (B, T_FEAT, V)
    assert out["frame_emb"].shape == (B, T_FEAT, 32)
    assert out["query_emb"].shape == (V, 32)
    assert torch.isfinite(out["frame_logits"]).all()
    if head != "frame":
        assert out["dist"].shape == (B, T_FEAT, V, 2)
        assert (out["dist"] >= 0).all()
    if head == "event":
        assert out["quality_logits"].shape == (B, T_FEAT, V)
    if head == "proposal":
        assert out["objectness_logits"].shape == (B, T_FEAT)
        assert out["proposal_dist"].shape == (B, T_FEAT, 2)
        assert out["proposal_index"].shape[1] <= T_FEAT


def test_upsampling_low_fps_backbone_to_25fps():
    model = make(feat_fps=6.25, out_fps=25.0)
    with torch.no_grad():
        out = model(torch.randn(B, 62, D), text=torch.randn(V, DQ))
    assert out["frame_logits"].shape[1] == 248


def test_out_fps_rule_enforced():
    with pytest.raises(ValueError):
        YOLIOConfig(feat_dim=D, query_dim=DQ, out_fps=10.0, feat_fps=10.0)


def test_scores_independent_of_other_queries_without_refiner():
    model = make()
    feats, text = torch.randn(B, T_FEAT, D), torch.randn(V, DQ)
    with torch.no_grad():
        full = model(feats, text=text)["frame_logits"]
        single = model(feats, text=text[:1])["frame_logits"]
    assert torch.allclose(full[..., :1], single, atol=1e-5)


def test_vocab_refiner_is_identity_at_init():
    cfg = YOLIOConfig(feat_dim=D, query_dim=DQ, embed_dim=32, vocab_refine=True)
    q = torch.randn(V, 32)
    assert torch.allclose(VocabRefiner(cfg).eval()(q), q)


def test_precompiled_vocabulary_matches_forward():
    model = make(vocab_refine=True)
    feats, text = torch.randn(B, T_FEAT, D), torch.randn(V, DQ)
    with torch.no_grad():
        q = model.compile_vocabulary(text=text)
        a = model(feats, text=text)["frame_logits"]
        b = model(feats, queries=q)["frame_logits"]
    assert torch.allclose(a, b)


def test_audio_and_fused_queries():
    model = make(use_fusion_gate=True)
    ex = torch.randn(V, 3, 20, D)
    with torch.no_grad():
        qa = model.compile_vocabulary(exemplars=ex)
        qf = model.compile_vocabulary(text=torch.randn(V, DQ), exemplars=ex)
    assert qa.shape == qf.shape == (V, 32)
    assert torch.allclose(qf.norm(dim=-1), torch.ones(V), atol=1e-5)


def test_learned_queries_closed_set():
    model = YOLIO(
        YOLIOConfig(feat_dim=D, learned_queries=7, d_model=32, embed_dim=32)
    ).eval()
    with torch.no_grad():
        out = model(torch.randn(B, T_FEAT, D), query_ids=torch.tensor([0, 3, 6]))
    assert out["frame_logits"].shape == (B, T_FEAT, 3)


def test_per_query_calibration_starts_at_global_values():
    a = make(calibration="global")
    b = make(calibration="per_query")
    b.audio.load_state_dict(a.audio.state_dict())
    b.query.load_state_dict(a.query.state_dict())
    feats, text = torch.randn(B, T_FEAT, D), torch.randn(V, DQ)
    with torch.no_grad():
        assert torch.allclose(
            a(feats, text=text)["frame_logits"],
            b(feats, text=text)["frame_logits"],
            atol=1e-5,
        )


def test_red_recurrence_hand_example():
    s = torch.tensor([0.0, 1.0, 0.0, 0.0]).view(1, 4, 1)
    e = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 4, 1)
    r = red_recurrence(s, e)
    assert r["presence"].flatten().tolist() == [0.0, 1.0, 1.0, 0.0]
    assert r["onset"].flatten().tolist() == [0.0, 1.0, 0.0, 0.0]
    assert r["offset"].flatten().tolist() == [0.0, 0.0, 0.0, 1.0]


# --- causal / streaming --------------------------------------------------------


def test_causal_gru_does_not_read_future_frames():
    net = make_audio(neck_layers=1)
    x = torch.randn(1, 50, 8)
    with torch.no_grad():
        a = net(x)
        x2 = x.clone()
        x2[:, 30:, 0] += 100.0
        b = net(x2)
    assert torch.allclose(a[:, :30], b[:, :30], atol=1e-6)


def test_lookahead_shift_moves_receptive_field():
    net = make_audio(neck_layers=1, lookahead_ms=80.0)
    assert net.lookahead_frames == 2
    x = torch.randn(1, 50, 8)
    with torch.no_grad():
        a = net(x)
        x2 = x.clone()
        x2[:, 30:, 0] += 100.0
        b = net(x2)
    assert torch.allclose(a[:, :28], b[:, :28], atol=1e-6)
    assert not torch.allclose(a[:, 28:], b[:, 28:], atol=1e-6)


def test_causal_resampling_uses_only_past_features():
    x = torch.arange(4, dtype=torch.float32).view(1, 4, 1)
    up = resample_time(x, 8, causal=True)
    assert up.flatten().tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("neck", ["bigru", "transformer", "hybrid"])
def test_causal_config_rejects_bidirectional_neck(neck):
    with pytest.raises(ValueError, match="causal=True needs neck"):
        YOLIOConfig(feat_dim=8, d_model=16, embed_dim=16, causal=True, neck=neck)


def test_config_rejects_unknown_neck():
    with pytest.raises(ValueError, match="neck must be one of"):
        YOLIOConfig(neck="unknown")


@pytest.mark.parametrize("neck", ["transformer", "hybrid"])
@pytest.mark.parametrize("feat_fps", [25.0, 16.0])
@torch.no_grad()
def test_attention_neck_ignores_padding_content(neck, feat_fps):
    model = make_audio(neck=neck, causal=False, feat_fps=feat_fps)
    features = torch.randn(2, 17, 8)
    valid = torch.arange(17)[None, :] < torch.tensor([[9], [13]])
    changed = features.masked_fill(~valid.unsqueeze(-1), float("nan"))
    torch.testing.assert_close(
        model(features, valid), model(changed, valid), rtol=0, atol=0
    )


@pytest.mark.parametrize("neck", ["transformer", "hybrid"])
@pytest.mark.parametrize("feat_fps", [25.0, 16.0])
@torch.no_grad()
def test_attention_neck_matches_unpadded_clips(neck, feat_fps):
    model = make_audio(neck=neck, causal=False, feat_fps=feat_fps)
    features = torch.randn(3, 17, 8)
    valid = torch.arange(17)[None, :] < torch.tensor([[9], [13], [0]])
    batched = model(features, valid)
    for index, length in enumerate((9, 13)):
        unpadded = model(features[index : index + 1, :length])
        torch.testing.assert_close(
            batched[index : index + 1, : unpadded.shape[1]], unpadded
        )


def test_lookahead_requires_causal():
    with pytest.raises(ValueError):
        YOLIOConfig(feat_dim=8, d_model=16, embed_dim=16, lookahead_ms=100.0)


def test_causal_model_forward_and_wildcard():
    cfg = YOLIOConfig(
        feat_dim=8,
        query_dim=6,
        d_model=16,
        embed_dim=16,
        neck="gru",
        causal=True,
        wildcard_queries=2,
    )
    model = YOLIO(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 25, 8), text=torch.randn(3, 6))
        w = model.wildcard_scores(out["frame_emb"])
    assert out["frame_logits"].shape == (2, 25, 3)
    assert w["wildcard_cos"].shape == (2, 25, 2)
    assert w["wildcard_score"].shape == (2, 2)


# --- loss ----------------------------------------------------------------------


def test_boundary_targets_single_event():
    pres = torch.zeros(1, 10, 1)
    pres[0, 2:6, 0] = 1
    bt = boundary_targets(pres, fps=10.0)
    assert bt["onset"].flatten().nonzero().flatten().tolist() == [2]
    assert bt["offset"].flatten().nonzero().flatten().tolist() == [6]
    assert abs(bt["d_on"][0, 3, 0].item() - 0.15) < 1e-6
    assert abs(bt["d_off"][0, 3, 0].item() - 0.25) < 1e-6
    assert bt["seg_len"][0, 3, 0].item() == 4
    assert bt["d_on"][0, 7, 0].item() == 0


def test_boundary_targets_two_events_and_edge():
    pres = torch.zeros(1, 8, 1)
    pres[0, 0:2, 0] = 1
    pres[0, 5:8, 0] = 1
    bt = boundary_targets(pres, fps=1.0)
    assert bt["onset"].flatten().nonzero().flatten().tolist() == [0, 5]
    assert bt["offset"].flatten().nonzero().flatten().tolist() == [2]
    assert bt["seg_len"][0, 6, 0].item() == 3


def test_iou_1d_perfect_and_partial():
    t = torch.tensor([[1.0, 1.0]])
    assert iou_1d(t, t).item() == 1.0
    assert abs(iou_1d(torch.tensor([[0.5, 1.0]]), t).item() - 0.75) < 1e-6


def test_dfl_minimised_at_target():
    logits = torch.full((1, 5), -10.0)
    logits[0, 2] = 10.0
    assert dfl_loss(logits, torch.tensor([5.0]), 10.0).item() < 1e-3
    assert dfl_loss(logits, torch.tensor([0.0]), 10.0).item() > 1.0


def test_invalid_pairs_are_ignored():
    model = YOLIO(
        YOLIOConfig(
            feat_dim=8,
            query_dim=6,
            d_model=16,
            embed_dim=16,
            head="event",
            event_hidden=4,
        )
    )
    out = model(torch.randn(2, 25, 8), text=torch.randn(3, 6))
    crit = YOLIOLoss("event", 25.0, 10.0, LossWeights())
    targets = torch.zeros(2, 25, 3)
    targets[0, 5:10, 1] = 1
    valid = torch.ones(2, 3)
    a = crit(out, targets, valid)["total"]
    flipped = targets.clone()
    flipped[1, :, 2] = 1
    valid[1, 2] = 0
    b = crit(out, flipped, valid)
    c = crit(out, targets, valid)
    assert torch.allclose(b["total"], c["total"])
    assert torch.isfinite(a) and set(b) >= {
        "presence",
        "iou",
        "dfl",
        "total",
    }
    b["total"].backward()


# --- decode --------------------------------------------------------------------


def test_frames_to_events_basic():
    p = np.zeros(20)
    p[5:10] = 0.9
    ev = frames_to_events(p, fps=10.0, threshold=0.5)
    assert len(ev) == 1 and ev[0][0] == 0.5 and ev[0][1] == 1.0


def test_median_filter_removes_single_frame_gap():
    x = np.array([1, 1, 0, 1, 1], dtype=np.float32)
    assert median_filter_1d(x, 3).tolist() == [1, 1, 1, 1, 1]


def test_proposals_nms_keeps_one_event_per_region():
    T, fps = 40, 10.0
    pres = np.zeros(T)
    pres[10:20] = 0.9
    dist = np.zeros((T, 2))
    centres = (np.arange(T) + 0.5) / fps
    dist[10:20, 0] = centres[10:20] - 1.0
    dist[10:20, 1] = 2.0 - centres[10:20]
    ev = proposals_to_events(pres, dist, fps, min_score=0.1)
    assert len(ev) == 1
    on, off, score = ev[0]
    assert abs(on - 1.0) < 1e-6 and abs(off - 2.0) < 1e-6 and score > 0.8


# --- proposal head / clip path / adapter (2026-11-26 stack) --------------------


def test_proposal_head_starts_as_frame_head():
    cfg = YOLIOConfig(
        feat_dim=D,
        query_dim=DQ,
        embed_dim=32,
        head="proposal",
        proposal_hidden=8,
        proposal_topk=3,
    )
    proposal = ProposalHead(cfg).eval()
    frame = FrameHead(cfg).eval()
    frame.calib.load_state_dict(proposal.calib.state_dict())
    f, q = torch.randn(B, T_FEAT, 32), torch.randn(V, 32)
    with torch.no_grad():
        a = proposal(f, q)["frame_logits"]
        b = frame(f, q)["frame_logits"]
    assert torch.allclose(a, b, atol=1e-6)


def test_query_adapter_is_identity_at_init_and_gets_gradient():
    cfg = YOLIOConfig(feat_dim=D, query_dim=DQ, embed_dim=32, query_adapter=True)
    adapter = QueryAdapter(cfg)
    q = torch.randn(V, 32)
    with torch.no_grad():
        assert torch.allclose(adapter(q), q, atol=1e-6)
    adapter(q).sum().backward()
    assert adapter.alpha.grad is not None
    assert adapter.alpha.grad.abs().item() > 0


def test_anchor_bank_is_identity_at_init_and_gets_gradient():
    cfg = YOLIOConfig(feat_dim=D, query_dim=DQ, embed_dim=32, anchor_bank=4)
    bank = AnchorBank(cfg)
    q = torch.randn(V, 32)
    with torch.no_grad():
        assert torch.allclose(bank(q), q, atol=1e-6)
    bank(q).sum().backward()
    assert bank.alpha.grad is not None
    assert bank.alpha.grad.abs().item() > 0


def test_proposal_head_ignores_padded_frames():
    cfg = YOLIOConfig(
        feat_dim=D,
        query_dim=DQ,
        embed_dim=32,
        head="proposal",
        proposal_hidden=8,
        proposal_topk=8,
    )
    head = ProposalHead(cfg).eval()
    frames = torch.randn(B, T_FEAT, 32)
    mask = torch.zeros(B, T_FEAT)
    mask[:, :20] = 1
    with torch.no_grad():
        out = head(frames, torch.randn(V, 32), frame_mask=mask)
    assert int(out["proposal_index"].max()) < 20


def test_clip_head_shapes_and_wildcard_gradient():
    model = make(clip_head=True, wildcard_queries=2)
    out = model(torch.randn(B, T_FEAT, D), text=torch.randn(V, DQ))
    assert out["clip_logits"].shape == (B, V)
    assert out["clip_presence"].shape == (B, V)
    assert out["wildcard_logits"].shape == (B, T_FEAT, 2)
    (out["clip_logits"].sum() + out["wildcard_logits"].sum()).backward()
    grad = model.query.wildcard.grad
    assert grad is not None and grad.abs().sum().item() > 0


def test_proposal_per_query_intervals_are_scattered_in_eval():
    model = make(head="proposal", proposal_hidden=8, proposal_topk=3)
    with torch.no_grad():
        out = model(torch.randn(B, T_FEAT, D), text=torch.randn(V, DQ))
    idx = out["proposal_index"]
    for b in range(B):
        for k in range(idx.shape[1]):
            assert torch.allclose(
                out["dist"][b, idx[b, k]], out["proposal_dist_pv"][b, k]
            )


def test_ontology_smoother_averages_related_queries():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    related = torch.tensor([[False, True], [True, False]])
    out = OntologySmoother(alpha=1.0)(q, related)
    assert torch.allclose(out[0], out[1])
    assert torch.allclose(out[0], torch.tensor([0.7071, 0.7071]), atol=1e-4)


def test_dfl_log_bins_are_fine_near_zero():
    centres = dfl_bin_centers(10.0, 64, "log", 0.1)
    assert torch.all(centres[1:] > centres[:-1])
    assert (centres[1] - centres[0]).item() < 0.01
    assert (centres[-1] - centres[-2]).item() > (centres[1] - centres[0]).item()


def test_proposal_loss_terms_and_frame_valid_mask():
    model = make(
        head="proposal",
        proposal_hidden=8,
        proposal_topk=3,
        clip_head=True,
        wildcard_queries=2,
    )
    out = model(torch.randn(B, T_FEAT, D), text=torch.randn(V, DQ))
    crit = YOLIOLoss("proposal", 25.0, 10.0, LossWeights(separate_pos_neg=True))
    targets = torch.zeros(B, T_FEAT, V)
    targets[0, 5:10, 1] = 1
    clip_targets = torch.zeros(B, V)
    clip_targets[0, 1] = 1
    valid = torch.ones(B, V)
    frame_valid = torch.ones(B, T_FEAT)
    frame_valid[1] = 0
    terms = crit(
        out,
        targets,
        valid,
        clip_targets=clip_targets,
        frame_valid=frame_valid,
    )
    assert {
        "presence",
        "objectness",
        "iou",
        "clip",
        "wildcard",
        "total",
    } <= set(terms)
    assert torch.isfinite(terms["total"])

    # The second clip has no frame supervision: flipping its frame targets must
    # not change the frame terms.
    flipped = targets.clone()
    flipped[1] = 1
    other = crit(
        out,
        flipped,
        valid,
        clip_targets=clip_targets,
        frame_valid=frame_valid,
    )
    assert torch.allclose(terms["presence"], other["presence"])
    assert torch.allclose(terms["objectness"], other["objectness"])


def test_clip_gate_multiplies_frame_presence_by_clip_prior():
    model = make(clip_head=True, clip_gate=True, learned_queries=V)
    out = model(torch.randn(B, T_FEAT, D), query_ids=torch.arange(V))
    assert out.get("gated_presence") is True
    clip = out["clip_presence"].unsqueeze(1)
    assert torch.all(out["presence"] <= clip + 1e-6)


def test_decoder_head_scores_and_is_padding_safe():
    model = make(head="decoder", decoder_layers=1, decoder_heads=4, learned_queries=V)
    feats = torch.randn(B, T_FEAT, D)
    mask = torch.ones(B, T_FEAT)
    mask[1, T_FEAT // 2 :] = 0
    out = model(feats, mask, query_ids=torch.arange(V))
    assert out["presence"].shape == (B, T_FEAT, V)
    assert torch.isfinite(out["presence"]).all()
    assert torch.isfinite(out["frame_logits"]).all()


def test_frame_mlp_head_is_a_capacity_control():
    model = make(head="frame_mlp", learned_queries=V)
    out = model(torch.randn(B, T_FEAT, D), query_ids=torch.arange(V))
    assert out["presence"].shape == (B, T_FEAT, V)
    assert torch.isfinite(out["presence"]).all()
