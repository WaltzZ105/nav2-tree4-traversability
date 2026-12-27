import unittest
import numpy as np
import torch
from torch.nn import functional as F
from eval_server import decide, decode
from training.traversal import (null_slots, dropped, ROWS, WORDS, geometry, decode_patterns,
                                endpoint, IDS, CLEAR, UNKNOWN, BLOCKED)
from training.tree4_head import loss_sums
from training.tree4_batch import verify_update
from training.memory import null_messages


class TestTraversal(unittest.TestCase):
    def test_schedule(self):
        slots = null_slots()
        self.assertEqual(len(slots), 289231)
        self.assertLess(slots.max(), ROWS)
        self.assertTrue((np.diff(slots) > 0).all())
        self.assertEqual(np.bincount(slots // 320).tolist(), [32] * 9038 + [15])
        self.assertEqual(null_messages(9)[1]["content"].count("<image>"), 9)
        source = np.arange(320)
        rows = torch.tensor([[i, i, int(i in dropped(0))] for i in reversed(range(320))])
        verify_update(source, 0, rows)
        rows[0, 0] = 0
        with self.assertRaises(ValueError):
            verify_update(source, 0, rows)

    def test_geometry(self):
        owners, amp, move = geometry()
        self.assertEqual(len({tuple(round(v, 6) for v in endpoint(w)) for w in WORDS}), 26)
        self.assertEqual((amp > .30).sum(), 256)
        self.assertEqual(move.sum(), 481)
        x = np.zeros((4, 40), dtype=np.uint8)
        x[0] = CLEAR
        x[1, WORDS.index("FFRF")] = CLEAR
        x[2, WORDS.index("FLF")] = UNKNOWN
        x[3] = x[2]
        x[3, WORDS.index("LFRF")] = CLEAR
        y, mask = decode_patterns(x)
        self.assertFalse(mask[:, ~move].any())
        self.assertTrue(mask[0, move].all())
        center = np.where(IDS == 15 * 37 + 18)[0].item()
        self.assertTrue(mask[1, center] and y[1, center] == 0)
        j = np.argmax(owners[WORDS.index("FLF")] * amp)
        self.assertFalse(mask[2, j])
        self.assertTrue(mask[3, j] and y[3, j] == 1)

    def test_reference_loss_and_gradients(self):
        h = torch.randn(5, 512, requires_grad=True)
        a = torch.randn(5, 512, 4, 4, requires_grad=True)
        y = dict(real=torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool),
                 null=torch.tensor([0, 1, 1, 1, 0], dtype=torch.bool),
                 mask=torch.ones_like(h).bool(), heat=torch.rand_like(h),
                 trav_mask=torch.zeros_like(h).bool(), action=torch.rand_like(a).softmax(-1))
        y["trav_mask"][1, 55:59] = True
        y["trav_mask"][2, 88:] = True
        n, t, act = loss_sums((h, a), y)
        torch.testing.assert_close(n, F.binary_cross_entropy_with_logits(
            h[0], y["heat"][0], pos_weight=torch.tensor(10.)))
        torch.testing.assert_close(t, sum(F.binary_cross_entropy_with_logits(
            h[i][y["trav_mask"][i]], y["heat"][i][y["trav_mask"][i]]) for i in [1, 2]))
        torch.testing.assert_close(act, -(a[0].log_softmax(-1) * y["action"][0]).sum() / 4)
        (.9 * n + .1 * t / 2 + act / 512).backward()
        self.assertFalse(a.grad[1:].any())
        self.assertFalse(h.grad[3:].any())
        self.assertFalse(h.grad[1][~y["trav_mask"][1]].any())
        self.assertTrue(h.grad[1, 55:59].all())

    def test_gate(self):
        h = torch.full((1, 512), -100.)
        a = torch.full((1, 512, 4, 4), -30.)
        t = torch.zeros_like(h)
        idx = np.flatnonzero(IDS >= 37)[:5].tolist()
        def emit(i, word):
            a[0, i].fill_(-30.)
            for k, c in enumerate(word):
                a[0, i, k, "FLRS".index(c)] = 30.
        for i, word, n, p in zip(idx, ["FFFF","LLFF","SSSS","FFSS","LLLL"],
                                  [.95,.85,.90,.89,.88], [.05,.98,1.,1.,1.]):
            emit(i, word)
            h[0, i] = torch.logit(torch.tensor(n))
            t[0, i] = torch.logit(torch.tensor(p), eps=1e-5)
        self.assertEqual(decide(h, a, lambda: t)["chosen"], "LLFF")
        self.assertEqual(decide(h, a, self.fail, 0)["query"], idx[0])
        h[0, idx[1]] = h[0, idx[0]]
        self.assertEqual(decide(h, a, lambda: torch.zeros_like(t))["query"], idx[0])
        for w in ("FFSS","SSSS","LLLL","RLRL"):
            emit(idx[0], w)
            self.assertEqual(decide(h, a, self.fail)["chosen"], w)
        h[0, np.flatnonzero(IDS < 37)[0]] = 9
        self.assertFalse(decide(h, a, self.fail)["gated"])
        for _ in range(32):
            h.normal_()
            a.normal_()
            result = decide(h, a, self.fail, 0)
            for k, v in decode(h, a).items():
                self.assertEqual(result[k], v)
