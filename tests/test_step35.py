"""Step 35: the third free OpenRouter slot is gone; five draft models are left."""

import unittest

import main
import providers


class FiveDraftModelsTest(unittest.TestCase):
    def test_the_three_lists_are_the_two_nemotrons(self):
        self.assertEqual(len(main.ENSEMBLE_MODELS), 2)
        self.assertTrue(all(m.startswith("nvidia/nemotron-") for m in main.ENSEMBLE_MODELS))
        self.assertEqual(list(providers.OPENROUTER_FREE_MODELS), main.ENSEMBLE_MODELS)
        self.assertEqual(main.FREE_OPENROUTER_MODELS, main.ENSEMBLE_MODELS)

    def test_removed_models_are_not_allowed(self):
        self.assertFalse([m for m in providers.MODELS if "dots-" in m or "glm" in m])

    def test_minimum_drafts_fit_the_models(self):
        self.assertEqual(len(main.ENSEMBLE_MODELS + main.EXTRA_DRAFT_MODELS), 5)
        self.assertLessEqual(main.MIN_DRAFTS, 5)
        # With every other provider out, both Nemotrons must answer.
        self.assertEqual(main.MIN_ENSEMBLE_MODELS, len(main.ENSEMBLE_MODELS))


if __name__ == "__main__":
    unittest.main()
