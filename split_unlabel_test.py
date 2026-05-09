## Lấy ngẫu nhiên 100 mẫu trong tập unlabel-test.json để gán thử nhãn bằng chatgpt 4o-mini

import json
import random

with open(r'C:\\Users\\Admin\\MyProject\\NCKH\\dataset_NCKH\\unlabel-test.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

random.shuffle(data)

part_size = 100
part1 = data[0:part_size]

output_dir = r'C:\\Users\\Admin\\MyProject\\NCKH\\dataset_NCKH'

output_path1 = f'{output_dir}\\unlabel-test-100-samples.json'

with open(output_path1, 'w', encoding='utf-8') as f:
    json.dump(part1, f, ensure_ascii=False, indent=2)

print(f"Part 1: {len(part1)} samples -> {output_path1}")
