"""Configuration and workflow parameter binding, independent of hardware."""
import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    profile_name: str
    profile: dict
    model_name: str
    model: dict
    workflow: Path
    projects: Path
    comfy_url: str


def configuration_directory(config_dir=None):
    load_dotenv(ROOT / '.env', override=False)
    return Path(config_dir or os.getenv('AI_CONFIG_DIR', ROOT / 'config')).expanduser().resolve()


def projects_directory():
    return Path(os.getenv('AI_PROJECTS_DIR', ROOT / 'projects')).expanduser().resolve()


def load_settings(profile=None, model=None, config_dir=None, *, inpainting=False):
    directory = configuration_directory(config_dir)
    profiles = yaml.safe_load((directory / 'profiles.yaml').read_text())['profiles']
    models = yaml.safe_load((directory / 'models.yaml').read_text())['models']
    profile_name = profile or os.getenv('AI_PROFILE', 'mac-dev')
    if profile_name not in profiles:
        raise ValueError(f'Unknown profile: {profile_name}')
    selected = profiles[profile_name]
    default_model = selected.get('inpaint_model_profile', 'sdxl-inpaint') if inpainting else selected['model_profile']
    model_name = model or default_model
    if model_name not in models:
        raise ValueError(f'Unknown model: {model_name}')
    selected_model = models[model_name]
    return Settings(profile_name, selected, model_name, selected_model,
                    (directory.parent / selected_model['workflow']).resolve(),
                    projects_directory(),
                    os.getenv('COMFY_URL', selected['comfy_url']))


def render_workflow(settings, parameters):
    graph = json.loads(settings.workflow.read_text())
    graph = copy.deepcopy(graph)
    for name, value in parameters.items():
        targets = settings.model.get('bindings', {}).get(name)
        if not targets:
            raise ValueError(f'No workflow binding for parameter: {name}')
        for node, field in targets:
            if str(node) not in graph or field not in graph[str(node)]['inputs']:
                raise ValueError(f'Invalid binding: {name} -> {node}.{field}')
            graph[str(node)]['inputs'][field] = value
    return graph
