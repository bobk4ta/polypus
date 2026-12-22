"""Step 35: GLM 5.3 replaced the delisted Dots3-Note in the free OpenRouter slot."""

import unittest

import main
import providers

GLM = "z-ai/glm-5.3:free"


class GlmSlotTest(unittest.TestCase):
    def test_the_three_lists_agree(self):
        self.assertIn(GLM, main.ENSEMBLE_MODELS)
        self.assertEqual(list(providers.OPENROUTER_FREE_MODELS), main.ENSEMBLE_MODELS)
        self.assertEqual(main.FREE_OPENROUTER_MODELS, main.ENSEMBLE_MODELS)

    def test_the_delisted_model_is_not_allowed(self):
        self.assertFalse([m for m in providers.MODELS if "dots-" in m])
        self.assertIn(f"openrouter/{GLM}", providers.MODELS)

    def test_reasoning_effort(self):
        self.assertEqual(main.ensemble_llm(GLM).litellm_kwargs["extra_body"], {"reasoning": {"effort": "high"}})
        other = main.ensemble_llm(main.ENSEMBLE_MODELS[0]).litellm_kwargs["extra_body"]
        self.assertEqual(other, {"reasoning": {"enabled": True}})


if __name__ == "__main__":
    unittest.main()
