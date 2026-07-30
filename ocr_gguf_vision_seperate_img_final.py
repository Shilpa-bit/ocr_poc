#!/usr/bin/env python3
"""
Prescription OCR using Chandra GGUF
Reliable approach: fixed-time read after sending prompt
"""

import sys, re, time, subprocess
from pathlib import Path
from datetime import datetime

try:
    import pandas as pd
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas"])
    import pandas as pd

try:
    import pexpect
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pexpect"])
    import pexpect

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_PATH    = "/Users/shilpa/python/models/chandra-Q8_0.gguf"
MMPROJ_PATH   = "/Users/shilpa/python/models/chandra-mmproj-q8_0.gguf"
IMAGE_FOLDER  = Path("/Users/shilpa/python/models/test")
OUTPUT_FOLDER = Path("/Users/shilpa/python/models/test/results")
LLAMA_CLI     = "/opt/homebrew/bin/llama-cli"

# How long to wait for the model to finish generating (seconds)
# Increase this if responses are being cut off
GENERATION_TIMEOUT = 800   # 5 minutes per image
# ───────────────────────────────────────────────────────────────────────────

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("Prescription OCR — Chandra GGUF (Vision Mode)")
print("=" * 70)

for label, path in [("Model ", MODEL_PATH), ("mmproj", MMPROJ_PATH)]:
    p = Path(path)
    if not p.exists():
        print(f"❌ {label} not found: {path}")
        sys.exit(1)
    print(f"✅ {label}: {p.name}  ({p.stat().st_size/(1024**3):.2f} GB)")
print()

IMAGE_EXTS  = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp'}
image_files = sorted([f for f in IMAGE_FOLDER.iterdir()
                      if f.suffix.lower() in IMAGE_EXTS])
print(f"Found {len(image_files)} image(s) to process")
if not image_files:
    sys.exit(1)
print()

OCR_PROMPT = (
    "Extract all readable text from this medical prescription "
    "exactly as it appears. Include hospital name, doctor name, "
    "patient name, PRN number, date, time, and all handwritten "
    "and printed content. Preserve the layout."
)

# ── Terminal cleaning ──────────────────────────────────────────────────────
def clean_terminal(raw: str) -> str:
    """Strip all terminal control sequences, backspace spinners, etc."""
    raw = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', raw)   # ANSI codes
    while '\x08' in raw:
        raw = re.sub(r'.\x08', '', raw)                 # backspace spinner
    raw = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', raw)
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')
    return raw

# Patterns that are never part of the OCR response
_NOISE = re.compile(
    r'(^\s*Prompt\s*:|Generation\s*:|\bt/s\b|<__media__>|'
    r'available commands|/exit|/regen|/clear|/read|/image|'
    r'Loaded media|Loading model|llama_|ggml_|'
    r'modalities\s*:|build\s*:|model\s*:|'
    r'^\s*[|\\/-]\s*$|'       # spinner chars on their own line
    r'^\s*▄|^\s*██|'
    r'^\s*>\s*$)',             # bare prompt character
    re.IGNORECASE | re.MULTILINE
)

def extract_response(full_output: str) -> str:
    """
    Extract only the model's OCR response from the full terminal output.
    Looks for the OCR prompt echo, then takes everything after it.
    """
    cleaned = clean_terminal(full_output)
    lines   = cleaned.split('\n')

    # Find where the OCR response starts — after the prompt echo
    anchor    = OCR_PROMPT[:40].lower()
    start_idx = None
    for idx, line in enumerate(lines):
        if anchor in line.lower():
            start_idx = idx + 1
            break

    # Fallback: after <__media__> marker
    if start_idx is None:
        for idx, line in enumerate(lines):
            if '<__media__>' in line:
                start_idx = idx + 1
                break

    # Last resort: skip the first 40% of lines (model loading noise)
    if start_idx is None:
        start_idx = max(0, int(len(lines) * 0.4))

    response_lines = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        # Stop at a bare '>' prompt
        if re.match(r'^>\s*$', stripped):
            break
        # Skip noise lines
        if _NOISE.search(line):
            continue
        response_lines.append(stripped)

    # Trim blank lines at edges
    while response_lines and not response_lines[0]:
        response_lines.pop(0)
    while response_lines and not response_lines[-1]:
        response_lines.pop()

    return '\n'.join(response_lines)


def read_until_done(child, timeout=800) -> str:
    """
    Read all output until generation stops.
    Detection: generation is done when no new text arrives for 3 seconds.
    """
    collected = ""
    deadline  = time.time() + timeout
    last_new  = time.time()

    print("  Reading response", end='', flush=True)
    while time.time() < deadline:
        try:
            chunk = child.read_nonblocking(size=4096, timeout=5)
            if chunk:
                collected += chunk
                last_new   = time.time()
                print('.', end='', flush=True)   # progress dots
        except pexpect.TIMEOUT:
            # No new data in 2s — check if we're done
            silence = time.time() - last_new
            if silence > 3 and len(collected) > 50:
                # 3 seconds of silence after getting some text = done
                print(f" done ({silence:.0f}s silence)")
                break
        except pexpect.EOF:
            print(" EOF")
            break

    if not collected:
        print(" (no output received)")
    return collected


def run_ocr(image_path: Path):
    """
    Full OCR pipeline for one image:
    1. Start llama-cli (no --image flag)
    2. Wait for '>' prompt
    3. Send /image <path> → wait for 'Loaded media'
    4. Send OCR prompt
    5. Read response until generation stops (silence detection)
    """
    cmd_list = [
        LLAMA_CLI,
        "-m",       MODEL_PATH,
        "--mmproj", MMPROJ_PATH,
        "-ngl",     "0",
        "-n",       "2048",
        "--temp",   "0.1"
    ]

    log_path = OUTPUT_FOLDER / f"_raw_{image_path.stem}.txt"
    log_fh   = open(log_path, 'w', encoding='utf-8')

    child = pexpect.spawnu(
        cmd_list[0],
        args=cmd_list[1:],
        timeout=700,
        encoding='utf-8'
    )
    child.logfile_read = log_fh

    try:
        # Step 1: Wait for model to load and show first '>'
        print("  Loading model...", end='', flush=True)
        child.expect(r'>\s*', timeout=180)
        print(" ready")

        # Step 2: Load image
        print("  Sending /image command...", end='', flush=True)
        child.sendline(f'/image {image_path}')

        # Wait for "Loaded media" — gives up to 60s
        idx = child.expect(['Loaded media', r'>\s*', pexpect.TIMEOUT], timeout=600)
        print(f" idx 1 -- {idx}")
        if idx == 0:
            print(" ✅ image loaded in context")
            # Consume the '>' that follows
            try:
                child.expect(r'>\s*', timeout=150)
            except pexpect.TIMEOUT:
                pass
        elif idx == 1:
            before = child.before or ""
            print(f"  idx 1 before - {before}")
            if 'Loaded media' in before:
                print(" ✅ image loaded in context")
            else:
                print(" ⚠️  no load confirmation")
        else:
            print(" ⚠️  timeout waiting for image load")

        print(f" idx 2 -- {idx}")
        # Brief pause to ensure image is fully in context
        time.sleep(1)

        print(f" idx 3 -- {idx}")
        # Step 3: Send OCR prompt
        print(f"  Sending OCR prompt...")
        child.sendline(OCR_PROMPT)

        # Step 4: Read response using silence detection
        # (more reliable than waiting for '>' which may never come)
        response_raw = read_until_done(child, timeout=GENERATION_TIMEOUT)

        return response_raw, log_path

    finally:
        log_fh.close()
        try:
            child.sendline('/exit')
            child.expect(pexpect.EOF, timeout=15)
        except Exception:
            child.terminate(force=True)


# ── Main processing loop ───────────────────────────────────────────────────
print("=" * 70)
print("Processing images...")
print("=" * 70)

results = []

for i, img in enumerate(image_files, 1):
    print(f"\n[{i}/{len(image_files)}] {img.name}")
    t0 = time.time()

    try:
        response_raw, log_path = run_ocr(img)
        elapsed = time.time() - t0

        extracted = extract_response(response_raw)

        if len(extracted) > 20:
            print(f"  ✅ Success ({len(extracted)} chars, {elapsed:.0f}s)")
            print(f"\n  ─── EXTRACTED TEXT ───────────────────────────")
            for line in extracted.split('\n'):
                print(f"  {line}")
            print(f"  ──────────────────────────────────────────────")

            results.append({
                'filename'           : img.name,
                'filepath'           : str(img),
                'extracted_text'     : extracted,
                'character_count'    : len(extracted),
                'word_count'         : len(extracted.split()),
                'processing_time_sec': round(elapsed),
                'status'             : 'success',
                'error'              : None,
                'processed_at'       : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            })
        else:
            print(f"  ⚠️  Response too short ({len(extracted)} chars)")
            print(f"  Raw log saved to: {log_path}")
            print(f"  Cleaned output tail:\n{clean_terminal(response_raw)[-300:]}")
            raise ValueError(f"Response too short: {len(extracted)} chars")

    except (pexpect.EOF, pexpect.TIMEOUT) as exc:
        elapsed = time.time() - t0
        err = 'EOF - process crashed' if isinstance(exc, pexpect.EOF) else 'Timeout'
        print(f"  ❌ {err} after {elapsed:.0f}s")
        results.append({
            'filename': img.name, 'filepath': str(img),
            'extracted_text': '', 'character_count': 0, 'word_count': 0,
            'processing_time_sec': round(elapsed), 'status': 'error',
            'error': err, 'processed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

    except Exception as exc:
        elapsed = time.time() - t0
        print(f"  ❌ {exc}")
        results.append({
            'filename': img.name, 'filepath': str(img),
            'extracted_text': '', 'character_count': 0, 'word_count': 0,
            'processing_time_sec': round(elapsed), 'status': 'error',
            'error': str(exc)[:200], 'processed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

# ── Save results ───────────────────────────────────────────────────────────
print()
df = pd.DataFrame(results)
ts = datetime.now().strftime('%Y%m%d_%H%M%S')

csv_path = OUTPUT_FOLDER / f"ocr_results_{ts}.csv"
df.to_csv(csv_path, index=False)
print(f"✅ CSV   → {csv_path}")

try:
    df_xl = df.copy()
    df_xl['extracted_text'] = df_xl['extracted_text'].apply(
        lambda x: re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', str(x))
    )
    xl_path = OUTPUT_FOLDER / f"ocr_results_{ts}.xlsx"
    df_xl.to_excel(xl_path, index=False, engine='openpyxl')
    print(f"✅ Excel → {xl_path}")
except Exception as e:
    print(f"⚠️  Excel skipped: {e}")

print()
print("=" * 70)
ok  = sum(1 for r in results if r['status'] == 'success')
bad = len(results) - ok
print(f"Total: {len(results)}   ✅ Success: {ok}   ❌ Failed: {bad}")
print("=" * 70)