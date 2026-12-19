minor
AuthenticateRequest.answers_until_receipt (optional, default false, outside the signed payload): true from a validator that keeps a `ResetPodGpuRequest`'s answer until its `GpuResetResultReceipt`, so the backend sets `answer_until_receipt` only on a socket that announced it. An older validator omits it.
