create table if not exists public.opencore_agent_state (
    agent_id text primary key,
    version bigint not null default 1,
    snapshot jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint opencore_agent_state_version_positive check (version > 0)
);

create index if not exists opencore_agent_state_snapshot_gin
    on public.opencore_agent_state using gin (snapshot jsonb_path_ops);

create or replace function public.opencore_touch_updated_at()
returns trigger
language plpgsql
security invoker
set search_path = public
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists opencore_agent_state_touch on public.opencore_agent_state;
create trigger opencore_agent_state_touch
    before update on public.opencore_agent_state
    for each row execute function public.opencore_touch_updated_at();

alter table public.opencore_agent_state enable row level security;

drop policy if exists opencore_agent_state_service_role on public.opencore_agent_state;
create policy opencore_agent_state_service_role
    on public.opencore_agent_state
    to service_role
    using (true)
    with check (true);
