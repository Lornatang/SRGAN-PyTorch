import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model
import utils
from image_quality_assessment import SSIM


class _StubFeatureExtractor(nn.Module):
    def __init__(self, nodes):
        super().__init__()
        self.nodes = nodes
        self.proj = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        return {node: self.proj(x) for node in self.nodes}


def _make_content_loss(nodes):
    loss_fn = model.ContentLoss.__new__(model.ContentLoss)
    nn.Module.__init__(loss_fn)
    loss_fn.feature_extractor = _StubFeatureExtractor(nodes)
    loss_fn.feature_extractor_nodes = nodes
    loss_fn.normalize = nn.Identity()
    return loss_fn


def _assignment_targets(node):
    targets = []
    for target in node.targets:
        if isinstance(target, (ast.Tuple, ast.List)):
            targets.extend(elt for elt in target.elts if isinstance(elt, ast.Name))
        elif isinstance(target, ast.Name):
            targets.append(target)
    return [target.id for target in targets]


class ContentLossGradientTests(unittest.TestCase):
    def test_content_loss_keeps_graph_and_backpropagates_to_sr(self):
        torch.manual_seed(0)
        nodes = ['features.0', 'features.1']
        loss_fn = _make_content_loss(nodes)
        sr = torch.rand(1, 3, 8, 8, requires_grad=True)
        gt = torch.rand(1, 3, 8, 8)

        feature_losses = loss_fn(sr, gt)
        self.assertTrue(feature_losses.requires_grad)
        self.assertEqual(tuple(feature_losses.shape), (len(nodes),))

        # Mirror the weighted sum used by train_gan.py.
        weighted_loss = torch.sum(torch.mul(torch.ones(len(nodes)), feature_losses))
        weighted_loss.backward()

        self.assertIsNotNone(sr.grad)
        self.assertGreater(sr.grad.abs().sum().item(), 0.0)
        self.assertIsNone(loss_fn.feature_extractor.proj.weight.grad)


class SchedulerResumeTests(unittest.TestCase):
    def _make_legacy_checkpoint(self, tmpdir, include_scheduler=None):
        torch.manual_seed(0)
        source_model = nn.Linear(4, 2)
        source_optimizer = torch.optim.Adam(source_model.parameters(), lr=1e-2)
        source_scheduler = torch.optim.lr_scheduler.MultiStepLR(source_optimizer, milestones=[1], gamma=0.1)
        inputs = torch.randn(2, 4)
        F.mse_loss(source_model(inputs), torch.randn(2, 2)).backward()
        source_optimizer.step()
        source_scheduler.step()

        checkpoint = {
            'epoch': 4,
            'psnr': 29.5,
            'ssim': 0.88,
            'state_dict': source_model.state_dict(),
            'optimizer': source_optimizer.state_dict(),
        }
        if include_scheduler is True:
            checkpoint['scheduler'] = source_scheduler.state_dict()
        elif include_scheduler is False:
            checkpoint['scheduler'] = None
        checkpoint_path = os.path.join(tmpdir, 'checkpoint.pth.tar')
        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path, source_model, source_optimizer, source_scheduler

    def _make_fresh_training_state(self):
        torch.manual_seed(1234)
        target_model = nn.Linear(4, 2)
        target_optimizer = torch.optim.Adam(target_model.parameters(), lr=1e-2)
        target_scheduler = torch.optim.lr_scheduler.MultiStepLR(target_optimizer, milestones=[1], gamma=0.1)
        return target_model, target_optimizer, target_scheduler

    def test_train_gan_saves_scheduler_state(self):
        tree = ast.parse((REPO_ROOT / 'train_gan.py').read_text(encoding='utf-8'))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'save_checkpoint'
        ]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIsInstance(call.args[0], ast.Dict)
            keys = {key.value for key in call.args[0].keys if isinstance(key, ast.Constant)}
            self.assertIn('scheduler', keys)

    def test_resume_restores_saved_scheduler_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path, source_model, _, source_scheduler = self._make_legacy_checkpoint(tmpdir, include_scheduler=True)
            target_model, target_optimizer, target_scheduler = self._make_fresh_training_state()
            loaded_model, ema_model, start_epoch, psnr, ssim, optimizer, scheduler = utils.load_resume_state_dict(
                target_model, None, target_optimizer, target_scheduler, False, path)
            self.assertIsNone(ema_model)
            self.assertEqual(start_epoch, 4)
            self.assertEqual(psnr, 29.5)
            self.assertEqual(ssim, 0.88)
            for name, tensor in source_model.state_dict().items():
                self.assertTrue(torch.equal(loaded_model.state_dict()[name], tensor))
            self.assertEqual(scheduler.last_epoch, source_scheduler.last_epoch)
            self.assertEqual(scheduler.get_last_lr(), source_scheduler.get_last_lr())
            self.assertEqual(optimizer.param_groups[0]['lr'], 1e-3)

    def test_resume_accepts_legacy_checkpoint_without_scheduler_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path, source_model, _, _ = self._make_legacy_checkpoint(tmpdir)
            target_model, target_optimizer, target_scheduler = self._make_fresh_training_state()
            with self.assertWarns(RuntimeWarning):
                loaded = utils.load_resume_state_dict(
                    target_model, None, target_optimizer, target_scheduler, False, path)
            self.assertEqual(len(loaded), 7)
            loaded_model, _, start_epoch, _, _, optimizer, scheduler = loaded
            self.assertEqual(start_epoch, 4)
            self.assertIs(scheduler, target_scheduler)
            for name, tensor in source_model.state_dict().items():
                self.assertTrue(torch.equal(loaded_model.state_dict()[name], tensor))
            self.assertEqual(optimizer.param_groups[0]['lr'], 1e-3)

    def test_resume_accepts_explicit_none_scheduler_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path, _, _, _ = self._make_legacy_checkpoint(tmpdir, include_scheduler=False)
            target_model, target_optimizer, target_scheduler = self._make_fresh_training_state()
            with self.assertWarns(RuntimeWarning):
                loaded = utils.load_resume_state_dict(
                    target_model, None, target_optimizer, target_scheduler, False, path)
            self.assertEqual(len(loaded), 7)


class BestSelectionTests(unittest.TestCase):
    def test_psnr_is_primary_metric_for_best_selection(self):
        update_best_metrics = getattr(utils, 'update_best_metrics', None)
        self.assertIsNotNone(update_best_metrics)
        is_best, best_psnr, best_ssim = update_best_metrics(30.0, 0.95, 0.0, 0.0)
        self.assertTrue(is_best)
        self.assertEqual((best_psnr, best_ssim), (30.0, 0.95))

        # PSNR improves while SSIM drops: the new PSNR high must still be saved.
        is_best, best_psnr, best_ssim = update_best_metrics(31.0, 0.90, best_psnr, best_ssim)
        self.assertTrue(is_best)
        self.assertEqual(best_psnr, 31.0)
        self.assertEqual(best_ssim, 0.95)

        # SSIM improves alone without improving the primary PSNR metric.
        is_best, best_psnr, best_ssim = update_best_metrics(30.5, 0.96, best_psnr, best_ssim)
        self.assertFalse(is_best)
        self.assertEqual(best_psnr, 31.0)
        self.assertEqual(best_ssim, 0.96)

    def test_training_scripts_use_update_best_metrics(self):
        for script in ('train_gan.py', 'train_net.py'):
            tree = ast.parse((REPO_ROOT / script).read_text(encoding='utf-8'))
            assignments = [
                node for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and 'is_best' in _assignment_targets(node)
            ]
            self.assertTrue(assignments, script)
            for node in assignments:
                self.assertIsInstance(node.value, ast.Call, script)
                self.assertEqual(ast.unparse(node.value.func), 'update_best_metrics', script)


class SSIMTests(unittest.TestCase):
    @staticmethod
    def _anti_correlated_pair(size=64, block=4, channels=3):
        pattern = ((torch.arange(size) // block + torch.arange(size)[:, None] // block) % 2).float()
        gt = pattern.expand(channels, size, size).unsqueeze(0).contiguous()
        return 1.0 - gt, gt

    @staticmethod
    def _reference_ssim(sr, gt, kernel, data_range=255.0):
        x = sr * data_range
        y = gt * data_range
        def filtered(tensor):
            return F.conv2d(tensor, kernel, stride=(1, 1), padding=(0, 0), groups=1)
        mu_x = filtered(x)
        mu_y = filtered(y)
        sigma_x = filtered(x * x) - mu_x.pow(2)
        sigma_y = filtered(y * y) - mu_y.pow(2)
        sigma_xy = filtered(x * y) - mu_x * mu_y
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        cs_map = (2 * sigma_xy + c2) / (sigma_x + sigma_y + c2)
        ssim_map = ((2 * mu_x * mu_y + c1) / (mu_x.pow(2) + mu_y.pow(2) + c1)) * cs_map
        return ssim_map.mean()

    def test_ssim_keeps_negative_correlation_instead_of_relu_clamping(self):
        sr, gt = self._anti_correlated_pair()
        ssim_model = SSIM(only_test_y_channel=False, data_range=255.0)
        score = ssim_model(sr, gt)
        self.assertEqual(tuple(score.shape), (1,))
        reference = self._reference_ssim(sr[:, :1], gt[:, :1], ssim_model.gaussian_kernel_window[:1])
        self.assertLess(reference.item(), -0.5)
        self.assertAlmostEqual(score[0].item(), reference.item(), places=4)

        metrics, cs_mean = SSIM(only_test_y_channel=False, get_cs_map=True, data_range=255.0)(sr, gt)
        self.assertLess(cs_mean.item(), -0.9)
        self.assertAlmostEqual(metrics.item(), reference.item(), places=4)

        identical = ssim_model(gt, gt)
        self.assertGreater(identical.item(), 0.99)


if __name__ == '__main__':
    unittest.main()
