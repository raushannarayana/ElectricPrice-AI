from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..orm import UserSetting
from ..schemas import SettingsModel

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("", response_model=SettingsModel)
def get_settings_(db: Session = Depends(get_db)):
    row = db.get(UserSetting, "preferences")
    return SettingsModel(**(row.value if row else {}))


@router.put("", response_model=SettingsModel)
def put_settings(body: SettingsModel, db: Session = Depends(get_db)):
    row = db.get(UserSetting, "preferences")
    if row is None:
        db.add(UserSetting(key="preferences", value=body.model_dump()))
    else:
        row.value = body.model_dump()
    db.commit()
    return body
