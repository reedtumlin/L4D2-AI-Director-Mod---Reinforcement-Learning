#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>

public Plugin myinfo = {
    name = "L4D2 RL Headless Bot Spawner",
    author = "RL Project",
    description = "Spawns survivor bots from RCON using the community-proven method.",
    version = "1.1"
};

public void OnPluginStart()
{
    RegAdminCmd("sm_rl_spawnbot", Command_SpawnBot, ADMFLAG_ROOT, "Spawn a survivor bot.");
}

public Action Command_SpawnBot(int client, int args)
{
    char character[32];
    if (args >= 1) GetCmdArg(1, character, sizeof(character));
    else character[0] = '\0';
    
    float origin[3] = {0.0, 0.0, 0.0};
    bool haveEntity = false;
    int entity = FindEntityByClassname(-1, "info_l4d1_survivor_spawn");
    if (entity == -1) entity = FindEntityByClassname(-1, "info_survivor_position");
    
    if (entity != -1) {
        GetEntPropVector(entity, Prop_Send, "m_vecOrigin", origin);
        haveEntity = true;
    }
    
    int bot = CreateFakeClient(character[0] ? character : "RL_Bot");
    if (bot == 0) {
        ReplyToCommand(client, "[RL] CreateFakeClient failed (server full?)");
        return Plugin_Handled;
    }
    
    DispatchKeyValue(bot, "classname", "SurvivorBot");
    
    if (!DispatchSpawn(bot)) {
        ReplyToCommand(client, "[RL] DispatchSpawn failed");
        KickClient(bot, "Spawn failed");
        return Plugin_Handled;
    }
    
    if (haveEntity) {
        TeleportEntity(bot, origin, NULL_VECTOR, NULL_VECTOR);
    }
    
    ChangeClientTeam(bot, 2);
    CreateTimer(1.0, Timer_KickBot, bot);
    
    ReplyToCommand(client, "[RL] Spawned bot '%s' (client %d)", character, bot);
    return Plugin_Handled;
}

public Action Timer_KickBot(Handle timer, any bot)
{
    if (IsClientConnected(bot) && IsFakeClient(bot)) {
        KickClient(bot, "Bot converted");
    }
    return Plugin_Continue;
}
