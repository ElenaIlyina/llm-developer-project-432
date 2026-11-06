from celery import Celery
from celery.signals import worker_process_init, worker_process_shutdown

from app.core.config import settings
from app.core.db import close_pool, open_pool

celery_app = Celery("card", broker=settings.rabbitmq_url, include=["app.workers.tasks"])
celery_app.conf.update(task_acks_late=True, task_reject_on_worker_lost=True)


@worker_process_init.connect
def start_pool(**kwargs):
    open_pool()


@worker_process_shutdown.connect
def stop_pool(**kwargs):
    close_pool()
