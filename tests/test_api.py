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
            weights_dir=PROJECT_ROOT / "models" / "birefnet_hr",
            workspace_dir=cls._tmp,
            data_dir=PROJECT_ROOT / "data",
            device="auto",
            half=True,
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
        self.assertEqual(health["model_name"], "BiRefNet_HR")
        self.assertEqual(health["input_size"], [2048, 2048])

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

    def test_05_multi_user_isolation_and_zip_download(self):
        from concurrent.futures import ThreadPoolExecutor
        import io, zipfile

        h_alice = {"X-User-Id": "alice"}
        h_bob = {"X-User-Id": "bob"}
        img_dir = str(PROJECT_ROOT / "data" / "images")

        # 1. alice 与 bob 同时导入同一目录，各自独立互不干扰
        self.assertEqual(self.client.post("/api/v1/sources/import-path", json={"path": img_dir}, headers=h_alice).status_code, 200)
        self.assertEqual(self.client.post("/api/v1/sources/import-path", json={"path": img_dir}, headers=h_bob).status_code, 200)

        # 2. alice 修改类别与标注，验证 bob 完全不受影响
        self.client.put("/api/v1/project/classes", json={
            "classes": [{"id": 0, "name": "alice_cls0", "color": "#10b981"}, {"id": 1, "name": "alice_cls1", "color": "#2563eb"}]
        }, headers=h_alice)

        # 3. 并发 GPU 推理（alice FP32 + bob FP16 同时请求共享 BiRefNet 引擎）
        def _seg(hdr, half):
            return self.client.post("/api/v1/segment/single", json={
                "image": "output_000000.jpg", "half": half, "color_filter": "blue"
            }, headers=hdr)

        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_seg, h_alice, False)
            fb = ex.submit(_seg, h_bob, True)
            ra, rb = fa.result(), fb.result()

        self.assertEqual(ra.status_code, 200, ra.text)
        self.assertEqual(rb.status_code, 200, rb.text)

        # 4. alice 确认第 1 张图，bob 保持未确认
        a_inst = dict(ra.json()["annotation"]["instances"][0], class_id=0, status="accepted")
        self.assertEqual(
            self.client.put("/api/v1/annotations", json={"image": "output_000000.jpg", "status": "done", "instances": [a_inst]}, headers=h_alice).status_code,
            200,
        )

        p_alice = self.client.get("/api/v1/project", headers=h_alice).json()
        p_bob = self.client.get("/api/v1/project", headers=h_bob).json()
        self.assertEqual(p_alice["user_id"], "alice")
        self.assertEqual(p_bob["user_id"], "bob")
        self.assertEqual(p_alice["classes"][0]["name"], "alice_cls0")
        self.assertEqual(p_bob["classes"][0]["name"], "class_0")
        self.assertEqual(len(p_bob["classes"]), 8)
        self.assertEqual(p_alice["stats"]["done"], 1)
        self.assertEqual(p_bob["stats"]["done"], 0)

        # 5. alice 导出仅导出已确认的 1 张（其余 5249 张跳过）并可下载 ZIP
        r_exp = self.client.post("/api/v1/export/yolo", json={"val_ratio": 0.0}, headers=h_alice)
        self.assertEqual(r_exp.status_code, 200, r_exp.text)
        rep = r_exp.json()
        self.assertEqual(rep["total_images"], 1)
        self.assertGreater(rep["skipped_images"], 5000)

        r_zip = self.client.get(f"/api/v1/export/yolo/download?name={rep['export_name']}&user_id=alice")
        self.assertEqual(r_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            names = zf.namelist()
            self.assertIn("data.yaml", names)
            self.assertIn("classes.txt", names)
            self.assertTrue(any(n.endswith("output_000000.txt") for n in names))

        # bob 不能访问 alice 的导出包
        r_bob_zip = self.client.get(f"/api/v1/export/yolo/download?name={rep['export_name']}&user_id=bob")
        self.assertEqual(r_bob_zip.status_code, 404)

    def test_06_batch_auto_label_and_restart_persistence(self):
        hdr = {"X-User-Id": "auto_user"}
        img_dir = str(PROJECT_ROOT / "data" / "images")
        self.assertEqual(
            self.client.post("/api/v1/sources/import-path", json={"path": img_dir}, headers=hdr).status_code, 200
        )

        # 手动确认第 0 张为空图，测试 skip_confirmed=True 不会覆盖人工结果
        self.assertEqual(
            self.client.put("/api/v1/annotations", json={"image": "output_000000.jpg", "status": "empty", "instances": []}, headers=hdr).status_code,
            200,
        )

        # 批量一键自动标注索引 0..3（自动归为 class_id=1，跳过已确认的第 0 张）
        r = self.client.post("/api/v1/segment/batch/start", json={
            "mode": "range",
            "start_idx": 0,
            "end_idx": 3,
            "batch_size": 2,
            "color_filter": "blue",
            "auto_accept": True,
            "auto_class_id": 1,
            "skip_confirmed": True,
        }, headers=hdr)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 2)  # 第 0 张被跳过，仅处理第 1、2 张

        for _ in range(60):
            st = self.client.get("/api/v1/segment/batch/status", headers=hdr).json()["batch"]
            if not st["running"]:
                break
            time.sleep(0.25)
        self.assertIsNone(st["error"])
        self.assertEqual(st["processed"], 2)

        # 验证第 0 张保持 empty，第 1 张自动标为 done 且所有实例 class_id=1, status=accepted
        ann0 = self.client.get("/api/v1/annotations?name=output_000000.jpg", headers=hdr).json()
        ann1 = self.client.get("/api/v1/annotations?name=output_000001.jpg", headers=hdr).json()
        self.assertEqual(ann0["status"], "empty")
        self.assertEqual(ann1["status"], "done")
        self.assertGreater(len(ann1["instances"]), 0)
        self.assertTrue(all(x["status"] == "accepted" and x["class_id"] == 1 for x in ann1["instances"]))

        # 模拟服务重启：用同一个 workspace_dir 重新 create_app，验证自动恢复目录与全部标注
        restarted_app = create_app(Settings(
            weights_dir=PROJECT_ROOT / "models" / "birefnet",
            workspace_dir=self._tmp,
            data_dir=PROJECT_ROOT / "data",
        ))
        c2 = TestClient(restarted_app)
        p2 = c2.get("/api/v1/project", headers=hdr).json()
        self.assertTrue(p2["ready"])
        self.assertEqual(p2["stats"]["done"], 2)
        self.assertEqual(p2["stats"]["empty"], 1)

        # 测试重命名当前用户空间（auto_user -> zhangsan），保留全部标注且拒绝覆盖已有用户 bob
        r_conflict = c2.post("/api/v1/users/rename", json={"new_user_id": "bob"}, headers=hdr)
        self.assertEqual(r_conflict.status_code, 409)

        r_ren = c2.post("/api/v1/users/rename", json={"new_user_id": "zhangsan"}, headers=hdr)
        self.assertEqual(r_ren.status_code, 200, r_ren.text)
        self.assertEqual(r_ren.json()["user_id"], "zhangsan")
        self.assertEqual(r_ren.json()["project"]["stats"]["done"], 2)
        self.assertEqual(r_ren.json()["project"]["stats"]["empty"], 1)

        # 换新浏览器直接用 zhangsan 访问，验证所有标注完整保留
        p_new = c2.get("/api/v1/project", headers={"X-User-Id": "zhangsan"}).json()
        self.assertTrue(p_new["ready"])
        self.assertEqual(p_new["stats"]["done"], 2)
        self.assertEqual(p_new["stats"]["empty"], 1)

        # 测试长时间未导入数据源的空用户自动清理 & 手动立即清理（绝不误删 zhangsan）
        self.assertEqual(c2.get("/api/v1/project", headers={"X-User-Id": "ghost_old"}).status_code, 200)
        self.assertEqual(c2.get("/api/v1/project", headers={"X-User-Id": "ghost_new"}).status_code, 200)
        # 将 ghost_old 的最后活跃时间回调到 TTL 之前
        restarted_app.state.container._last_seen["ghost_old"] = time.time() - 7200

        users_after_gc = [u["user_id"] for u in c2.get("/api/v1/users", headers={"X-User-Id": "zhangsan"}).json()["users"]]
        self.assertNotIn("ghost_old", users_after_gc)
        self.assertIn("ghost_new", users_after_gc)
        self.assertIn("zhangsan", users_after_gc)

        # 手动一键清理空空间：立即删除 ghost_new，保留 zhangsan
        r_clean = c2.post("/api/v1/users/cleanup", headers={"X-User-Id": "zhangsan"})
        self.assertEqual(r_clean.status_code, 200, r_clean.text)
        self.assertIn("ghost_new", r_clean.json()["deleted"])
        remaining_uids = [u["user_id"] for u in r_clean.json()["users"]]
        self.assertNotIn("ghost_new", remaining_uids)
        self.assertIn("zhangsan", remaining_uids)

    def test_07_vram_cache_release_and_idle_unload(self):
        import torch

        hdr = {"X-User-Id": "vram_user"}
        img_dir = str(PROJECT_ROOT / "data" / "images")
        self.assertEqual(
            self.client.post("/api/v1/sources/import-path", json={"path": img_dir}, headers=hdr).status_code, 200
        )

        # 触发一次推理以加载模型
        r_seg = self.client.post(
            "/api/v1/segment/single",
            json={"image": "output_000000.jpg", "force_infer": True, "color_filter": "blue"},
            headers=hdr,
        )
        self.assertEqual(r_seg.status_code, 200, r_seg.text)
        engine = self.app.state.container.engine
        self.assertTrue(engine.is_loaded)

        # 刚推理完不应被空闲卸载
        self.assertFalse(engine.unload_if_idle(idle_seconds=300))
        self.assertTrue(engine.is_loaded)

        # 模拟超过空闲超时，验证自动卸载并释放显存
        alloc_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        engine._last_used_at = time.monotonic() - 600
        self.assertTrue(engine.unload_if_idle(idle_seconds=300))
        self.assertFalse(engine.is_loaded)
        if torch.cuda.is_available():
            # 模型权重（FP16 ~460MB / FP32 ~860MB）应已完全释放，仅剩少量 cuBLAS/cuDNN 上下文工作区
            self.assertGreater(alloc_before, 350 * 1024 * 1024)
            self.assertLess(torch.cuda.memory_allocated(), 64 * 1024 * 1024)
            self.assertLess(torch.cuda.memory_reserved(), 128 * 1024 * 1024)

        # 卸载后再次推理可无缝自动重新加载
        r_seg2 = self.client.post(
            "/api/v1/segment/single",
            json={"image": "output_000000.jpg", "force_infer": True, "color_filter": "blue"},
            headers=hdr,
        )
        self.assertEqual(r_seg2.status_code, 200, r_seg2.text)
        self.assertTrue(engine.is_loaded)

        # 手动卸载 API 验证
        r_u1 = self.client.post("/api/v1/model/unload")
        self.assertEqual(r_u1.status_code, 200, r_u1.text)
        self.assertTrue(r_u1.json()["unloaded"])
        self.assertFalse(r_u1.json()["model_loaded"])

        r_u2 = self.client.post("/api/v1/model/unload")
        self.assertEqual(r_u2.status_code, 200, r_u2.text)
        self.assertFalse(r_u2.json()["unloaded"])
        self.assertFalse(r_u2.json()["model_loaded"])


if __name__ == "__main__":
    unittest.main()
