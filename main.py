from core.scenario import run_scenario_from_config, load_scenario_config, CONFIG_DIR


if __name__ == "__main__":
    config_path = CONFIG_DIR / 'salop_config_switching_demo.json'
    config = load_scenario_config(config_path)
    run_scenario_from_config(config)
    
