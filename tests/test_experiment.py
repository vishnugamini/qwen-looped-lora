"""Small CPU checks. No pretrained weights or dataset download needed."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from run import LoRALinear, adapters, collate, compute_loss, configure, plan_batches
from prepare_babi import parse


def model_with_adapters():
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=28, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=8,
                         max_position_embeddings=128, attention_dropout=0.)
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config)
    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in ['q_proj', 'v_proj']:
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name)))
    return model


class LoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_adapters_preserve_original_logits(self):
        model = model_with_adapters().eval()
        original = copy.deepcopy(model)
        for layer in original.model.layers:
            for name in ['q_proj', 'v_proj']:
                setattr(layer.self_attn, name, getattr(layer.self_attn, name).base)
        configure(model, 1)
        ids = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            torch.testing.assert_close(model(ids, use_cache=False).logits,
                                       original(ids, use_cache=False).logits, rtol=0, atol=0)

    def test_sharing_causality_and_gradients(self):
        model = model_with_adapters()
        original = configure(model, 3)
        self.assertEqual(len(model.model.layers), 36)
        self.assertIs(model.model.layers[10], model.model.layers[14])
        self.assertIs(model.model.layers[10], model.model.layers[18])
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(trainable, {id(p) for _, p in adapters(original)})
        counts = [0] * 28
        hooks = []
        for i, layer in enumerate(original):
            def count(module, inputs, output, i=i):
                counts[i] += 1
            hooks.append(layer.register_forward_hook(count))
        ids = torch.tensor([[1, 2, 3, 4]])
        model.eval()
        with torch.no_grad():
            full = model(ids, use_cache=False).logits
        for hook in hooks:
            hook.remove()
        self.assertEqual(counts, [3 if 10 <= i < 14 else 1 for i in range(28)])
        with torch.no_grad():
            prefix = model(ids[:, :2], use_cache=False).logits
        torch.testing.assert_close(prefix, full[:, :2], rtol=1e-4, atol=1e-6)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        model.train()
        loss = full = model(ids, use_cache=False).logits.square().mean()
        loss.backward()
        for _, parameter in adapters(original):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(sum(p.grad.abs().sum().item() for _, p in adapters(original)), 0)
        torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3).step()
        for name, p in model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)

    def test_checkpointed_gradients_match(self):
        direct = model_with_adapters()
        checked = copy.deepcopy(direct)
        configure(direct, 2)
        configure(checked, 2)
        checked.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        ids = torch.tensor([[1, 2, 3]])
        for model in [direct, checked]:
            model.train()
            model(ids, use_cache=False).logits.square().mean().backward()
        for a, b in zip(direct.parameters(), checked.parameters()):
            if a.requires_grad:
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6)

    def test_answer_loss_matches_explicit_positions(self):
        model = model_with_adapters()
        configure(model, 2)
        rows = [dict(tokens=[1, 2, 3], positions=[1, 2], targets=[3, 4]),
                dict(tokens=[5, 6], positions=[1], targets=[7])]
        batch = collate(rows, 0, torch.device('cpu'))
        actual = compute_loss(model, batch)
        logits = model(batch[0], attention_mask=batch[1], use_cache=False).logits
        explicit = torch.stack([torch.nn.functional.cross_entropy(logits[i, pos].float(), torch.tensor(target))
                                for i, row in enumerate(rows)
                                for pos, target in zip(row['positions'], row['targets'])]).mean()
        torch.testing.assert_close(actual, explicit)


class DataTests(unittest.TestCase):
    def test_parser_resets_stories_and_excludes_previous_answers(self):
        rows = parse('1 Mary went to the hall.\n2 Where is Mary?\thall\t1\n'
                     '3 John went to the kitchen.\n4 Where is John?\tkitchen\t3\n'
                     '1 Sandra went to the garden.\n2 Where is Sandra?\tgarden\t1\n')
        self.assertEqual([r['story_id'] for r in rows], [0, 0, 1])
        self.assertEqual(rows[1]['context'], 'Mary went to the hall.\nJohn went to the kitchen.')
        self.assertEqual(rows[2]['context'], 'Sandra went to the garden.')

    def test_batch_plan_visits_every_example_once_and_is_repeatable(self):
        rows = [{'tokens': list(range(i % 31 + 1))} for i in range(515)]
        plan = plan_batches(rows, 8, 42)
        self.assertEqual(sorted(i for batch in plan for i in batch), list(range(515)))
        self.assertEqual(plan, plan_batches(rows, 8, 42))
        self.assertNotEqual(plan, plan_batches(rows, 8, 43))


if __name__ == '__main__':
    unittest.main()
