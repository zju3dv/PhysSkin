import tempfile
import unittest
from pathlib import Path

import numpy as np

from physskin.checkpoint import load_checkpoint
from physskin.infer import DEFAULT_ENCODER, DEFAULT_MODELS, infer_mesh, load_mesh


class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.obj = self.d / "tetra.obj"
        self.obj.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
            "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"
        )
        self.bad = self.d / "lfs.ptr"
        self.bad.write_text("version https://git-lfs.github.com/spec/v1\n")
        self.flat = self.d / "flat.obj"
        self.flat.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")


    def tearDown(self):
        self.tmp.cleanup()

    def test_infer_mesh(self):
        for name, checkpoint in DEFAULT_MODELS.items():
            with self.subTest(model=name):
                for path in (checkpoint, DEFAULT_ENCODER):
                    if not path.is_file() or path.stat().st_size < 256:
                        self.skipTest(f"Download {path.name} with git lfs pull")
                out = infer_mesh(self.obj, model_name=name, device="cpu", chunk_size=2)
                np.testing.assert_array_equal(
                    out["vertices"], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
                )
                self.assertEqual(out["faces"].shape, (4, 3))
                weights = out["weights"]
                self.assertEqual(weights.shape, (4, 17))
                self.assertTrue(np.isfinite(weights).all())
                np.testing.assert_allclose(weights[:, -1], 0.5, atol=1e-6)
                np.testing.assert_allclose(np.linalg.norm(weights, axis=0), 1, atol=1e-5)

    def test_obj_materials_keep_vertex_order(self):
        self.obj.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
            "vt 0 0\nvt 1 1\nusemtl a\nf 1/1 2/1 3/1\n"
            "usemtl b\nf 2/2 3/1 4/1\n"
        )
        mesh = load_mesh(self.obj)
        self.assertEqual(mesh.vertices.shape, (4, 3))
        np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [1, 2, 3]])

    def test_invalid_lfs_pointer(self):
        with self.assertRaisesRegex(ValueError, "git lfs pull"):
            load_checkpoint(self.bad)

    def test_zero_area_geometry_raises(self):
        with self.assertRaisesRegex(ValueError, "surface area"):
            load_mesh(self.flat)


if __name__ == "__main__":
    unittest.main()
