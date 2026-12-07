# Reference jobs

`chest_mobile_casual.json` is runnable without a reference. For combined mode use
the dashboard to upload/select images with documented permission. The saved spec
then contains real `reference_id` and `content_reference_id` library IDs.

For API clients: POST /api/references returns the real ID. Set
`reference_mode=style_and_shape`, put the style ID in `reference_id` and the
canvas ID in `content_reference_id`. To use one image for both roles, explicitly
provide its ID in both fields. Do not paste Windows filesystem paths.
