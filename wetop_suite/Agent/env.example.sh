# Copy to env.local.sh next to start.sh and set the paths on the evaluation server.
export WETOP_ISAAC_PYTHON="/path/to/wetop-sim/bin/python"       # WET-OP, Isaac Sim 4.1
export WETOP_CHECKPOINT="/path/to/wetop-pi05-55k-inference"     # bundle root
export WETOP_SAM3_PYTHON="/path/to/sam3-env/bin/python"          # also runs the controller by default
export WETOP_SAM3_CHECKPOINT="/path/to/sam3.pt"
# 55k bundles supply cache/ and use openpi/.venv/bin/python by default.
# export WETOP_OPENPI_PYTHON="/path/to/openpi-env/bin/python"
# export OPENPI_DATA_HOME="/path/to/cache"
# export WETOP_AGENT_PYTHON="/path/to/controller-env/bin/python"
# export WETOP_JPEG_LIB="/path/to/libjpeg-turbo/lib"
# To reuse a running SAM3 service:
# export WETOP_SAM3_URL="http://127.0.0.1:18762"
# Set to direct when the server reaches BuyCode without an HTTP CONNECT proxy.
# export WETOP_BUYCODE_PROXY=direct
