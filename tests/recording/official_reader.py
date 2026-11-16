"""Reads every sample recording with the official MCAP Python reader and compares
each message with what Caliper's writer wrote, listed by write_samples in
expected.txt: channel, sequence, log time, length and CRC-32, in file order.

usage: python official_reader.py <folder>
"""
import os
import sys
import zlib

from mcap.reader import make_reader


def main(folder):
    want = {}
    with open(os.path.join(folder, "expected.txt"), encoding="utf-8") as fh:
        for line in fh:
            name, channel, sequence, log_time, length, crc = line.rstrip("\n").split("\t")
            want.setdefault(name, []).append((int(channel), int(sequence), int(log_time), int(length), int(crc)))
    if not want:
        print("official reader: no messages listed")
        return 1
    failed = 0
    for name in sorted(want):
        with open(os.path.join(folder, name), "rb") as fh:
            reader = make_reader(fh)
            profile = reader.get_header().profile
            got = [
                (m.channel_id, m.sequence, m.log_time, len(m.data), zlib.crc32(m.data))
                for _, _, m in reader.iter_messages(log_time_order=False)
            ]
        same = got == want[name] and profile == "caliper"
        print(f"official reader {name}: {len(got)} messages, profile {profile}, {'the same' if same else 'DIFFERENT'}")
        if not same:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
