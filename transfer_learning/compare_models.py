"""Create a measured comparison; never substitute fabricated candidate scores."""
import argparse
import json
from pathlib import Path


def compare(paths, output):
    results = [json.loads(Path(p).read_text(encoding='utf-8')) for p in paths]
    if len({r['manifest_sha256'] for r in results}) != 1:
        raise ValueError('Comparisons require the same manifest')
    identities = [[(p['path'], p['true']) for p in r['predictions']] for r in results]
    if any(x != identities[0] for x in identities[1:]):
        raise ValueError('Test samples or labels differ')
    lines = ['# So sánh mô hình trên cùng tập test', '',
             '| Mô hình | Số ảnh | Accuracy | Macro F1 | Balanced accuracy |',
             '|---|---:|---:|---:|---:|']
    for result in results:
        m = result['metrics']
        lines.append(f"| {Path(result['model']).name} | {m['samples']} | {m['accuracy']:.2%} | {m['macro_f1']:.2%} | {m['balanced_accuracy']:.2%} |")
    lines += ['', 'Các chỉ số là kết quả nội bộ trên dữ liệu đã chia theo nhóm ID suy ra từ tên tệp.',
              'Nguồn huấn luyện của WASM cũ không được kiểm chứng: tập này chỉ chắc chắn được giữ riêng khỏi huấn luyện ứng viên mới.',
              'Không dùng tập test để chọn checkpoint hoặc điều chỉnh ngưỡng. Không suy ra hiệu quả lâm sàng.',
              'TFLite mới chưa tự động được tích hợp vào WASM cũ; cần kiểm thử thiết bị trước triển khai.', '']
    Path(output).write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    compare(args.results, args.output)
