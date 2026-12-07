minor
`ExternalVolumeInfo.endpoint` and `ExternalVolumeInfo.region` (optional): the S3-compatible store and region a backup or restore repository lives in, when it is not AWS S3. The validator passes both to the executor's restic repository; an older peer omits them and the repository stays on AWS S3, as before.
