"""Regression checks for one-to-one matching, overlap painting and empty predictions."""
import unittest

import numpy as np

from scripts.sam_masks import build_label_map, iou_matrix, match


class MatchingTests(unittest.TestCase):
    def test_threshold_and_one_to_one_assignment(self):
        iou = np.array([[0.7, 0.9], [0.5, 0.6], [0.49, 0.2]])
        self.assertEqual(match(iou, 0.5), [(0, 1, 0.9), (1, 0, 0.5)])

    def test_small_mask_overwrites_larger_mask(self):
        pred = np.ones((2, 3, 3), dtype=bool)
        pred[0] = False
        pred[0, 1, 1] = True
        result = build_label_map(pred, [(0, 0, 1.0), (1, 1, 0.8)], [7, 2], (3, 3))
        self.assertEqual(result[1, 1], 7)
        self.assertEqual(np.count_nonzero(result == 2), 8)

    def test_empty_candidate_set(self):
        pred = np.empty((0, 3, 4), dtype=bool)
        gt = np.ones((2, 3, 4), dtype=bool)
        scores = iou_matrix(pred, gt)
        self.assertEqual(scores.shape, (0, 2))
        matches = match(scores, 0.5)
        self.assertFalse(build_label_map(pred, matches, [1, 2], (3, 4)).any())
