from pydantic import StrictBool

from app.schemas.cards import ContractModel


class InjectionVerdict(ContractModel):
    suspicious: StrictBool
