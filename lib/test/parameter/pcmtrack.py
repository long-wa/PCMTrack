from pathlib import Path
from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.pcmtrack.config import cfg, update_config_from_file


def parameters(yaml_name: str):
    params = TrackerParams()
    prj_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir
    # update default config from yaml file
    yaml_file = os.path.join(prj_dir, 'experiments/pcmtrack/%s.yaml' % yaml_name)
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    folder = Path(save_dir) / 'checkpoints' / 'train' / 'pcmtrack' / yaml_name
    filename = f'PCMTrack_ep{cfg.TEST.EPOCH:04d}.pth.tar'
    legacy_name = filename.replace('PCMTrack', 'OSTrack')
    candidates = [folder / filename, folder / legacy_name]
    params.checkpoint = str(next((path for path in candidates if path.is_file()), candidates[0]))

    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params
