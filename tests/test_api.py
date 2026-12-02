"""SegLabel 端到端集成测试：覆盖零参数启动、多源导入、FWHM 分割、视频连续推理、可视化下载与 YOLO 导出。"""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from seglabel.core.config import PROJECT_ROOT, Settings
from seglabel.main import create_app


class TestSegLabelAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="seglabel_test_", dir=str(PROJECT_ROOT / "workspace" if (PROJECT_ROOT / "workspace").exists() else PROJECT_ROOT)))
        settings = Settings(
            weights_dir=PROJECT_ROOT / "models" / "birefnet",
            workspace_dir=cls._tmp,
            data_dir=PROJECT_ROOT / "data",
            device="auto",
            half=False,
        )
        cls.app = create_app(settings)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp.exists():
            shutil.rmtree(cls._tmp)

    def test_01_zero_arg_boot_and_static(self):
        r_index = self.client.get("/")
        self.assertEqual(r_index.status_code, 200)
        for asset in ("/static/css/app.css", "/static/js/api.js", "/static/js/canvas.js", "/static/js/video_studio.js", "/static/js/app.js"):
            self.assertEqual(self.client.get(asset).status_code, 200, asset)

        health = self.client.get("/api/v1/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["weights_exists"])

        proj = self.client.get("/api/v1/project").json()
        self.assertFalse(proj["ready"])
        self.assertTrue(len(proj["quick_paths"]) >= 1)

    def test_02_import_dir_segment_fwhm_visualize_and_export(self):
        img_dir = PROJECT_ROOT / "data" / "images"
        r = self.client.post("/api/v1/sources/import-path", json={"path": str(img_dir)})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["kind"], "image_dir")
        self.assertGreater(r.json()["project"]["stats"]["total"], 0)

        items = self.client.get("/api/v1/images?offset=0&limit=3").json()["items"]
        img0, img1 = items[0]["name"], items[1]["name"]

        # BiRefNet + Optical FWHM + 蓝色预筛
        r_seg = self.client.post("/api/v1/segment/single", json={
            "image": img0,
            "refine_mode": "fwhm",
            "fwhm_ratio": 0.45,
            "simplify_eps": 0.25,
            "color_filter": "blue",
        })
        self.assertEqual(r_seg.status_code, 200, r_seg.text)
        ann = r_seg.json()["annotation"]
        self.assertTrue(ann["has_prob"])
        self.assertGreaterEqual(len(ann["instances"]), 2)

        # 保存两类实例 + 负样本空图
        inst0 = dict(ann["instances"][0], class_id=0, status="accepted")
        inst1 = dict(ann["instances"][1], class_id=1, status="accepted")
        self.assertEqual(
            self.client.put("/api/v1/annotations", json={"image": img0, "status": "done", "instances": [inst0, inst1]}).status_code,
            200,
        )
        self.assertEqual(
            self.client.put("/api/v1/annotations", json={"image": img1, "status": "empty", "instances": []}).status_code,
            200,
        )

        # 下载可视化效果图 PNG
        r_vis = self.client.get(f"/api/v1/images/visualize?name={img0}")
        self.assertEqual(r_vis.status_code, 200)
        self.assertEqual(r_vis.headers["content-type"], "image/png")
        self.assertGreater(len(r_vis.content), 10000)

        # 导出 YOLO-seg
        r_exp = self.client.post("/api/v1/export/yolo", json={"val_ratio": 0.5, "seed": 42})
        self.assertEqual(r_exp.status_code, 200, r_exp.text)
        rep = r_exp.json()
        self.assertEqual(rep["total_images"], 2)
        self.assertEqual(rep["total_instances"], 2)
        self.assertEqual(rep["empty_images"], 1)
        self.assertTrue(Path(rep["data_yaml"]).is_file())

    def test_03_single_image_and_upload(self):
        sample = PROJECT_ROOT / "data" / "images" / "output_000000.jpg"
        r = self.client.post("/api/v1/sources/import-path", json={"path": str(sample)})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["kind"], "single_image")

        with open(sample, "rb") as f:
            r_up = self.client.post("/api/v1/sources/upload-images", files=[("files", ("test_up.jpg", f, "image/jpeg"))])
        self.assertEqual(r_up.status_code, 200, r_up.text)
        self.assertEqual(r_up.json()["kind"], "uploads")

    def test_04_video_import_continuous_inference_preview_and_download(self):
        vid_dir = PROJECT_ROOT / "data" / "videos"
        r = self.client.post("/api/v1/sources/import-path", json={"path": str(vid_dir)})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["kind"], "video_dir")
        vid_id = r.json()["videos"][0]["id"]

        # 运行 4 帧连续 BiRefNet + FWHM 视频推理
        r_job = self.client.post("/api/v1/videos/jobs", json={
            "video_id": vid_id,
            "batch_size": 2,
            "max_frames": 4,
            "stride": 2,
            "refine_mode": "fwhm",
            "fwhm_ratio": 0.45,
            "color_filter": "blue",
        })
        self.assertEqual(r_job.status_code, 200, r_job.text)
        job_id = r_job.json()["job_id"]

        for _ in range(60):
            st = self.client.get(f"/api/v1/videos/jobs/{job_id}").json()
            if st["status"] != "running":
                break
            time.sleep(0.25)

        self.assertEqual(st["status"], "completed", st)
        self.assertEqual(st["processed_frames"], 4)

        # 逐帧预览 JPEG
        r_frame = self.client.get(f"/api/v1/videos/jobs/{job_id}/frame?index=2")
        self.assertEqual(r_frame.status_code, 200)
        self.assertEqual(r_frame.headers["content-type"], "image/jpeg")

        # 下载可视化 MP4
        r_dl = self.client.get(f"/api/v1/videos/jobs/{job_id}/download")
        self.assertEqual(r_dl.status_code, 200)
        self.assertGreater(len(r_dl.content), 10000)

        # 抽帧导入图片标注工作区
        r_ext = self.client.post(f"/api/v1/videos/jobs/{job_id}/extract-frame", json={"frame_index": 1})
        self.assertEqual(r_ext.status_code, 200, r_ext.text)
        self.assertTrue(r_ext.json()["project"]["ready"])


if __name__ == "__main__":
    unittest.main()
