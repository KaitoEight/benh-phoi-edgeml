"""Package audited original images and portable training code for Colab."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def notebook():
    cells = []
    def md(text):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)})
    def code(text):
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': text.splitlines(True),
                      'execution_count': None, 'outputs': []})
    md('''# Huấn luyện MobileNetV2 — dữ liệu đã kiểm toán
Chọn **Runtime → Change runtime type → GPU** trước khi chạy.
Tải `pneumonia_colab_bundle.zip` lên Google Drive của bạn. Notebook chỉ đọc tệp ZIP bạn chỉ định.
Dữ liệu gồm 5.825 ảnh; ID bệnh nhân suy ra từ tên tệp, chưa xác minh danh tính thực. Không dùng kết quả để chẩn đoán.
Các ảnh gốc không bị thay đổi. Test không tham gia huấn luyện, hiệu chuẩn INT8 hoặc chọn checkpoint.
''')
    code('''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
ARCHIVE = Path('/content/drive/MyDrive/pneumonia_colab_bundle.zip')  # sửa nếu lưu nơi khác
assert ARCHIVE.is_file(), f'Chưa tìm thấy {ARCHIVE}'
''')
    code('''import os, zipfile
WORK = Path('/content/pneumonia_validated')
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(ARCHIVE) as z:
    for info in z.infolist():
        target = (WORK / info.filename).resolve()
        assert target.is_relative_to(WORK.resolve()), 'Đường dẫn ZIP không hợp lệ'
    z.extractall(WORK)
os.chdir(WORK)
print('Đã giải nén vào', WORK)
''')
    md('## 1. Kiểm tra môi trường, dữ liệu và test tự động')
    code('''import tensorflow as tf
import numpy as np
import PIL
import subprocess, sys, json
print('Python:', sys.version, 'TensorFlow:', tf.__version__, 'NumPy:', np.__version__, 'Pillow:', PIL.__version__)
assert tf.config.list_physical_devices('GPU'), 'Chọn GPU trong Runtime rồi chạy lại.'
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
subprocess.run([sys.executable, '-m', 'transfer_learning.verify_manifest', '--manifest', 'manifest.json'], check=True)
''')
    md('## 2. Kiểm tra nhanh toàn bộ đường huấn luyện → xuất TFLite\nChỉ lấy ít ảnh từ train/validation, không dùng test. Nếu bước này lỗi, dừng và giữ log để sửa môi trường.')
    code('''from collections import Counter
manifest = json.loads(Path('manifest.json').read_text())
small = dict(manifest)
counts = Counter()
small['rows'] = []
for row in manifest['rows']:
    key = (row['split'], row['label'])
    limit = {'train': 12, 'val': 4}.get(row['split'], 0)
    if counts[key] < limit:
        small['rows'].append(row)
        counts[key] += 1
Path('smoke_manifest.json').write_text(json.dumps(small, indent=2))
from datetime import datetime, timezone
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
subprocess.run([sys.executable, '-m', 'transfer_learning.validated_training', '--manifest', 'smoke_manifest.json',
                '--output', f'runs/smoke_{RUN_ID}', '--warmup', '1', '--finetune', '1'], check=True)
''')
    md('## 3. Huấn luyện chính thức\n20 epochs tối đa cho đầu phân loại và 8 epochs fine-tuning, có early stopping. Chọn checkpoint bằng validation loss. Lưu checkpoint lên Drive để tránh mất kết quả khi runtime ngắt.')
    code('''OUTPUT = Path('/content/drive/MyDrive/PneumoniaRuns') / RUN_ID
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, '-u', '-m', 'transfer_learning.validated_training', '--manifest', 'manifest.json',
       '--output', str(OUTPUT), '--warmup', '20', '--finetune', '8']
log_path = OUTPUT.parent / f'{RUN_ID}_training.log'
with log_path.open('w') as log:
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end='')
        log.write(line)
        log.flush()
    if process.wait() != 0:
        raise RuntimeError(f'Huấn luyện thất bại, xem {log_path}')
print('Đã lưu mô hình:', OUTPUT)
''')
    md('## 4. Đánh giá trên 876 ảnh test và so sánh baseline\nKhông sửa hyperparameter theo kết quả test. Chỉ kết luận cải thiện khi số đo hỗ trợ. Nguồn huấn luyện WASM cũ không xác minh được, nên baseline không phải bằng chứng kiểm định độc lập của mô hình cũ.')
    code('''results = ['baseline_wasm.json']
for artifact in ['model.keras', 'model_float32.tflite', 'model_int8.tflite']:
    report = OUTPUT / (artifact.replace('.', '_') + '_test.json')
    subprocess.run([sys.executable, '-m', 'transfer_learning.evaluate_validated', '--manifest', 'manifest.json',
                    '--model', str(OUTPUT / artifact), '--output', str(report)], check=True)
    results.append(str(report))
subprocess.run([sys.executable, '-m', 'transfer_learning.compare_models', *results,
                '--output', str(OUTPUT / 'COMPARISON.md')], check=True)
from IPython.display import Markdown, display
display(Markdown((OUTPUT / 'COMPARISON.md').read_text()))
''')
    md('## 5. Lưu gói kết quả\nGồm mô hình, thứ tự nhãn, metadata, lịch sử huấn luyện, báo cáo và dự đoán từng ảnh. TFLite mới chưa thay thế WASM trên giao diện. Cần tích hợp đúng runtime và kiểm thử thiết bị riêng.')
    code('''import shutil, hashlib
shutil.copy2('manifest.json', OUTPUT / 'manifest.json')
shutil.copy2('baseline_wasm.json', OUTPUT / 'baseline_wasm.json')
shutil.copy2(log_path, OUTPUT / 'training.log')
(OUTPUT / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
archive = shutil.make_archive(str(OUTPUT), 'zip', OUTPUT)
print('Gói kết quả trên Drive:', archive)
print('SHA256:', hashlib.sha256(Path(archive).read_bytes()).hexdigest())
''')
    for i, cell in enumerate(cells):
        cell['id'] = f'cell-{i:02d}'
    return {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'colab': {'name': 'Validated_Pneumonia_Training.ipynb'}, 'accelerator': 'GPU',
                         'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
            'cells': cells}


def build(manifest_path, baseline_path, output_dir):
    root = Path(__file__).resolve().parent.parent
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'pneumonia_colab_bundle.zip'
    if archive.exists():
        raise FileExistsError(archive)
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    original_manifest_hash = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8'))
    if baseline['manifest_sha256'] != original_manifest_hash:
        raise ValueError('Baseline/manifest mismatch')
    mapping = {r['path']: f"dataset/{r['label']}/{Path(r['path']).name}" for r in manifest['rows']}
    manifest['source'] = 'dataset'
    for row in manifest['rows']:
        row['path'] = mapping[row['path']]
    for row in manifest['excluded']:
        row['path'] = Path(row['path']).name
    manifest['original_manifest_sha256'] = original_manifest_hash
    portable = json.dumps(manifest, indent=2).encode()
    for row in baseline['predictions']:
        row['path'] = mapping[row['path']]
    baseline['original_manifest_sha256'] = original_manifest_hash
    baseline['manifest_sha256'] = hashlib.sha256(portable).hexdigest()
    baseline['model'] = 'wasm_library/edge-impulse-standalone.wasm'
    scripts = ['training_data.py', 'training_metrics.py', 'validated_training.py',
               'evaluate_validated.py', 'compare_models.py', 'verify_manifest.py', 'wasm_evaluate.js',
               'build_colab_package.py']
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('manifest.json', portable)
        z.writestr('baseline_wasm.json', json.dumps(baseline, indent=2))
        for script in scripts:
            z.write(root / 'transfer_learning' / script, 'transfer_learning/' + script)
        for test in (root / 'tests').glob('test_training*.py'):
            z.write(test, 'tests/' + test.name)
        for name in ('edge-impulse-standalone.js', 'edge-impulse-standalone.wasm'):
            z.write(root / 'wasm_library' / name, 'wasm_library/' + name)
        for i, (source, destination) in enumerate(mapping.items()):
            z.write(source, destination)
            if (i + 1) % 1000 == 0:
                print(f'Packaged {i+1}/{len(mapping)} images', flush=True)
    nb = output / 'Validated_Pneumonia_Training.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    digest = file_hash(archive)
    (output / 'SHA256SUMS.txt').write_text(f'{digest}  {archive.name}\n', encoding='utf-8')
    print(f'Created {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)', flush=True)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.manifest, args.baseline, args.output)
