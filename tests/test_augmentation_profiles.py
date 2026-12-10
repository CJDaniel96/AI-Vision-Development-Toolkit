import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from main import main
from vision_toolkit.augmentation_profiles import load_profiles
from vision_toolkit.image_augmentation_script import detect_and_load_annotations


TOOLKIT = Path(__file__).resolve().parents[1] / 'main.py'


class AugmentationProfilesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / 'profiles.json'

    def test_shared_recipe_and_portrait_output_work_in_all_three_cli_modes(self):
        self.config.write_text(json.dumps({'shared': {
            'test_bright': [{
                'transform': 'RandomBrightnessContrast',
                'brightness_limit': [0.2, 0.2],
                'contrast_limit': 0,
                'p': 1,
            }],
        }}))
        profiles = load_profiles(self.config)
        for mode, default in (('image_only', 'default'), ('annotated', 'hz_pde'), ('obb', 'mixed')):
            self.assertIn(default, profiles[mode])

        for mode in ('annotated', 'image-only', 'obb'):
            with self.subTest(mode=mode):
                source, output = self.root / mode, self.root / f'{mode}-out'
                source.mkdir()
                image = np.zeros((32, 64, 3), dtype=np.uint8)
                image[4:16, 8:24] = 100
                cv2.imwrite(str(source / 'sample.png'), image)
                if mode == 'annotated':
                    (source / 'sample.txt').write_text('3 .25 .3125 .25 .375\n')
                if mode == 'obb':
                    (source / 'sample.txt').write_text('3 .125 .125 .375 .125 .375 .5 .125 .5\n')
                selection = '--image_only_profile' if mode == 'image-only' else '-a'
                completed = subprocess.run(
                    [sys.executable, str(TOOLKIT), 'augment', mode,
                     '-i', str(source), '-o', str(output),
                     '--config', str(self.config), selection, 'test_bright',
                     '--output_orientation', 'portrait'],
                    cwd=self.root, capture_output=True, text=True, check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                images = list(output.rglob('*.png'))
                self.assertEqual(len(images), 1)
                np.testing.assert_array_equal(cv2.imread(str(images[0])), np.rot90(image + 51, -1))
                if mode == 'annotated':
                    fields = next((output / 'labels').glob('*.txt')).read_text().split()
                    np.testing.assert_allclose(list(map(float, fields)), [3, .6875, .25, .375, .25])
                if mode == 'obb':
                    fields = next((output / 'labels').glob('*.txt')).read_text().split()
                    np.testing.assert_allclose(
                        list(map(float, fields)), [3, .875, .125, .875, .375, .5, .375, .5, .125],
                    )

    def test_image_only_uses_augmented_dimensions_and_leaves_squares_alone(self):
        self.config.write_text(json.dumps({'image_only': {
            'test_pad': [{
                'transform': 'PadIfNeeded', 'min_height': 80, 'min_width': 64,
                'position': 'top_left', 'p': 1,
            }],
        }}))
        source = self.root / 'input'
        source.mkdir()
        image = np.full((32, 64, 3), 100, dtype=np.uint8)
        square = np.arange(80 * 80 * 3, dtype=np.uint8).reshape(80, 80, 3)
        cv2.imwrite(str(source / 'wide.png'), image)
        cv2.imwrite(str(source / 'square.png'), square)
        padded = np.pad(image, ((0, 48), (0, 0), (0, 0)))

        for orientation in ('keep', 'portrait', 'landscape'):
            with self.subTest(orientation=orientation):
                output = self.root / orientation
                self.assertEqual(main([
                    'augment', 'image-only', '-i', str(source), '-o', str(output),
                    '--config', str(self.config), '--image_only_profile', 'test_pad',
                    '--output_orientation', orientation,
                ]), 0)
                expected = np.rot90(padded, -1) if orientation == 'landscape' else padded
                np.testing.assert_array_equal(cv2.imread(str(output / 'aug_wide.png')), expected)
                np.testing.assert_array_equal(cv2.imread(str(output / 'aug_square.png')), square)

    def test_overriding_connector_replaces_the_entire_recipe(self):
        recipe = [{'transform': 'RandomGamma', 'gamma_limit': [98, 102], 'p': 1}]
        self.config.write_text(json.dumps({'shared': {'connector': recipe}}))
        profiles = load_profiles(self.config)
        for mode in profiles:
            self.assertEqual(profiles[mode]['connector'], recipe)

    def test_invalid_recipes_fail_validation(self):
        for mode, spec in (
            ('obb', {'transform': 'Affine'}),
            ('shared', {'transform': 'HorizontalFlip'}),
            ('annotated', {'transform': 'RandomGamma', 'typo': 1}),
            ('image_only', {'transform': 'OneOf', 'p': 1.5, 'transforms': []}),
        ):
            with self.subTest(mode=mode):
                self.config.write_text(json.dumps({mode: {'example': [spec]}}))
                with self.assertRaisesRegex(ValueError, rf'{mode}\.example'):
                    load_profiles(self.config)

    def test_annotated_mode_skips_obb_instead_of_reinterpreting_coordinates(self):
        label = self.root / 'obb.txt'
        label.write_text('0 .25 .25 .75 .25 .75 .75 .25 .75\n')
        loaded = detect_and_load_annotations(label.with_suffix('.png'), self.root)
        self.assertEqual(loaded, (None, None, None, None, None))


if __name__ == '__main__':
    unittest.main()
