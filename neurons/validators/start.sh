b=/root/.cache/huggingface/hub/models--$(echo @REPO@ | sed 's|/|--|')/blobs
{ mkdir -p $b && find $b -xtype l -delete && find /lium/model -type f -regextype posix-extended -regex '.*/[0-9a-f]{64}' -exec ln -sft $b {} +; } || true
