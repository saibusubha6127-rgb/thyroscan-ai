with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for idx, line in enumerate(lines):
    line_num = idx + 1
    if '#0F2043' in line or 'Blues' in line or 'qualitative.Prism' in line:
        print(f"Line {line_num}: {line.strip()}")
