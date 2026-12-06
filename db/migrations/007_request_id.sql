ALTER TABLE model_calls ALTER COLUMN job_id DROP NOT NULL;
ALTER TABLE model_calls ADD COLUMN request_id text;
CREATE INDEX model_calls_request_id_idx ON model_calls(request_id);
