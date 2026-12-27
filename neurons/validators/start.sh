b=/root/.cache/huggingface/hub/models--$(echo @REPO@ | sed 's|/|--|')/blobs
{ mkdir -p $b && find $b -xtype l -delete && find /lium/model -type f -readable -regextype posix-extended -regex '.*/[0-9a-f]{64}' | xargs -r ln -sft $b ; } 2>/dev/null || true
