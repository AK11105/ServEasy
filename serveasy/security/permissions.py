def require_scope(identity, scope: str) -> None:
    if scope not in identity.scopes:
        raise PermissionError(f"Missing Scope: {scope}")


def can_access_job(identity, job) -> bool:
    """A tenant may read its own jobs. Admins may read any job. Jobs recorded before
    tenancy was tracked (tenant_id is None) stay readable, as they were."""
    if "admin" in identity.scopes:
        return True
    owner = getattr(job, "tenant_id", None)
    return owner is None or owner == identity.tenant_id
