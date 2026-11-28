minor
`ExecutorSpecRequest.rental_held_failures` (optional): the events of checks that failed this cycle and did not end it only because a renter's pod is live (an idle node's cycle ends on them, as `validation_event`), so the backend can record them as the node's validation failure.
