"""Deleting a downloaded model (``models --delete``, the app's 削除 button) and the unknown-id error."""

import contextlib
import io
import os
import tempfile
import unittest

from gpuensemble_planner import cli, hub


def touch(path: str, size: int = 10) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)


class DeleteLocalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.entry = {"id": "m", "name": "M Q4", "hf_repo": "org/M-GGUF", "hf_quant": "Q4_K_M"}
        self.folder = os.path.join(self.dir, "org__M-GGUF")

    def files(self) -> list[str]:
        out = []
        for root, _, names in os.walk(self.dir):
            out += [os.path.relpath(os.path.join(root, n), self.folder).replace(os.sep, "/") for n in names]
        return sorted(out)

    def test_removes_the_model_its_projector_and_the_folder(self) -> None:
        touch(os.path.join(self.folder, "M-Q4_K_M-00001-of-00002.gguf"), 100)
        touch(os.path.join(self.folder, "M-Q4_K_M-00002-of-00002.gguf"), 50)
        touch(os.path.join(self.folder, "mmproj-M-F16.gguf"), 5)
        removed, freed = hub.delete_local(self.entry, self.dir)
        self.assertEqual(len(removed), 3)
        self.assertEqual(freed, 155)
        self.assertFalse(os.path.exists(self.folder))

    def test_a_download_in_progress_goes_too(self) -> None:
        touch(os.path.join(self.folder, "M-Q4_K_M.gguf.part"), 30)
        touch(os.path.join(self.folder, "M-Q4_K_M.gguf.lock"), 1)
        removed, _ = hub.delete_local(self.entry, self.dir)
        self.assertEqual(len(removed), 2)
        self.assertFalse(os.path.exists(self.folder))

    def test_another_quantization_and_other_files_are_kept(self) -> None:
        touch(os.path.join(self.folder, "M-Q4_K_M.gguf"))
        touch(os.path.join(self.folder, "M-UD-Q4_K_M.gguf"))
        touch(os.path.join(self.folder, "Q2_K", "M-Q2_K.gguf"))
        touch(os.path.join(self.folder, "mmproj-M-F16.gguf"))
        touch(os.path.join(self.folder, "notes.txt"))
        other = {"id": "m-ud", "hf_repo": "org/M-GGUF", "hf_quant": "UD-Q4_K_M"}
        hub.delete_local(self.entry, self.dir, keep=[self.entry, other])
        # the projector stays while another model file is in the folder
        self.assertEqual(self.files(), ["M-UD-Q4_K_M.gguf", "Q2_K/M-Q2_K.gguf", "mmproj-M-F16.gguf", "notes.txt"])

    def test_a_variant_that_is_no_catalog_entry_is_kept(self) -> None:
        # (a file the user kept after taking its entry off the list: the same tag fits its name)
        touch(os.path.join(self.folder, "M-Q4_K_M.gguf"))
        touch(os.path.join(self.folder, "M-UD-Q4_K_M.gguf"))
        removed, _ = hub.delete_local(self.entry, self.dir, keep=[self.entry])
        self.assertEqual(len(removed), 1)
        self.assertEqual(self.files(), ["M-UD-Q4_K_M.gguf"])

    def test_a_file_two_tags_fit_is_the_download_of_the_longer_tag(self) -> None:
        short = {"id": "m-q2", "name": "M Q2", "hf_repo": "org/M-GGUF", "hf_quant": "Q2_K"}
        long = {"id": "m-ud-q2", "name": "M UD Q2", "hf_repo": "org/M-GGUF", "hf_quant": "UD-Q2_K_XL"}
        touch(os.path.join(self.folder, "M-UD-Q2_K_XL.gguf"))
        # the short tag fits the name too, but the file is the other entry's download: nothing to delete
        self.assertEqual(hub.delete_local(short, self.dir, keep=[short, long]), ([], 0))
        self.assertEqual(self.files(), ["M-UD-Q2_K_XL.gguf"])
        removed, _ = hub.delete_local(long, self.dir, keep=[short, long])
        self.assertEqual(len(removed), 1)
        self.assertFalse(os.path.exists(self.folder))

    def test_the_other_entrys_download_in_progress_is_kept(self) -> None:
        short = {"id": "m-q2", "name": "M Q2", "hf_repo": "org/M-GGUF", "hf_quant": "Q2_K"}
        long = {"id": "m-ud-q2", "name": "M UD Q2", "hf_repo": "org/M-GGUF", "hf_quant": "UD-Q2_K_XL"}
        touch(os.path.join(self.folder, "M-Q2_K.gguf"))
        touch(os.path.join(self.folder, "M-UD-Q2_K_XL.gguf.part"))
        removed, _ = hub.delete_local(short, self.dir, keep=[short, long])
        self.assertEqual(len(removed), 1)
        self.assertEqual(self.files(), ["M-UD-Q2_K_XL.gguf.part"])

    def test_nothing_of_this_model_leaves_the_projector(self) -> None:
        # (only the projector is there: it is not this entry's download, and nothing is deleted)
        touch(os.path.join(self.folder, "mmproj-M-F16.gguf"))
        self.assertEqual(hub.delete_local(self.entry, self.dir), ([], 0))
        self.assertEqual(self.files(), ["mmproj-M-F16.gguf"])

    def test_nothing_downloaded(self) -> None:
        self.assertEqual(hub.delete_local(self.entry, self.dir), ([], 0))

    def test_command(self) -> None:
        catalog = os.path.join(self.dir, "catalog.json")
        with open(catalog, "w", encoding="utf-8") as f:
            f.write('{"models": [{"id": "m", "name": "M Q4", "hf_repo": "org/M-GGUF", "hf_quant": "Q4_K_M", '
                    '"rank": 1, "file_gib": 1, "params_b": 1}]}')
        touch(os.path.join(self.folder, "M-Q4_K_M.gguf"), 2 * 1024**2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["models", "--delete", "m", "--dir", self.dir, "--catalog", catalog])
        self.assertEqual(code, 0)
        self.assertIn("deleted M Q4: 1 file(s)", out.getvalue())
        self.assertFalse(os.path.exists(self.folder))


class UnknownIdTest(unittest.TestCase):
    def test_close_ids_not_the_whole_list(self) -> None:
        entries = [{"id": i} for i in ("gpt-oss-120b", "gpt-oss-20b", "qwen4-35b-a3b", "qwen3-8b", "phi-4")]
        text = cli.unknown_id("gpt-oss-12b", entries)
        self.assertIn("did you mean: gpt-oss-120b", text)
        self.assertNotIn("phi-4", text)
        self.assertIn("models` lists every id", text)


if __name__ == "__main__":
    unittest.main()
