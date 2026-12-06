CREATE TABLE model_calls (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id text NOT NULL REFERENCES jobs(id),
    model text NOT NULL,
    operation text NOT NULL,
    input_tokens bigint,
    output_tokens bigint,
    cost numeric,
    duration_ms bigint NOT NULL,
    status text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX model_calls_job_id_idx ON model_calls(job_id);
