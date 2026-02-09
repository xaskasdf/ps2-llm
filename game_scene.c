/* PS2 LLM Demo - Scene Configuration */

#include "../ps2_biw_engine/include/biw_scene_config.h"

void game_configure_scene(biw_scene_config_t* config)
{
    (void)config;
}

void game_configure_scene_by_id(biw_scene_config_t* config, int scene_id)
{
    (void)scene_id;
    game_configure_scene(config);
}
