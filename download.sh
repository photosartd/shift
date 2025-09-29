#!/bin/sh

# Install dependency
#python3 -m pip install -r requirements.txt

# Example commands to downaload from all 1fps images and convert them into hdf5.
DATASETH_PATH="/app/share04_datasets/shift"
python3 download.py --view "[front, left_45, left_90, right_45, right_90]" --group "[img, flow, depth, seq, det_2d]" --split "all" --framerate "all" --shift "discrete" ${DATASETH_PATH}
#python3 -m shift_dev.io.to_hdf5 "${DATASETH_PATH}/**/*.zip" --zip -j 4
