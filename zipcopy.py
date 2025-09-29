import zipfile
import sys

def merge_zips_fast(output_zip, input_zips):
    with zipfile.ZipFile(output_zip, "w") as zout:
        for zname in input_zips:
            with zipfile.ZipFile(zname, "r") as zin:
                for info in zin.infolist():
                    if info.filename in zout.namelist():
                        print(f"Skipping duplicate: {info.filename}")
                        continue

                    # Open source entry as raw bytes (no decompression)
                    with zin.open(info, "r") as src:
                        # Copy raw compressed data directly
                        raw_data = src.read()

                    # Create a new ZipInfo entry for output
                    new_info = zipfile.ZipInfo(filename=info.filename,
                                               date_time=info.date_time)
                    new_info.compress_type = info.compress_type
                    new_info.external_attr = info.external_attr
                    new_info.comment = info.comment
                    new_info.create_system = info.create_system
                    new_info.extra = info.extra
                    new_info.file_size = info.file_size
                    new_info.compress_size = info.compress_size
                    new_info.CRC = info.CRC

                    # Write raw compressed data (no recompression)
                    zout.writestr(new_info, raw_data)

if __name__ == "__main__":
    # Example: python merge_fast.py merged.zip part1.zip part2.zip part3.zip
    output = sys.argv[1]
    inputs = sys.argv[2:]
    merge_zips_fast(output, inputs)
