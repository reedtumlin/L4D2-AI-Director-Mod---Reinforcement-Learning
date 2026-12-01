#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>

public Plugin myinfo = {
    name = "L4D2 RL Holdout Bot Spawner",
    author = "RL Project",
    description = "Spawns survivor bots using the map's holdout spawn entity.",
    version = "1.0",
    url = ""
};

public void OnPluginStart()
{
    RegAdminCmd("sm_spawn_rl_holdout", Command_SpawnHoldout, ADMFLAG_ROOT, "Spawn a survivor bot at a holdout spawn point.");
}

public Action Command_SpawnHoldout(int client, int args)
{
    // Find a valid holdout spawn entity on the map.
    int entity = FindEntityByClassname(-1, "info_l4d1_survivor_spawn");
    if (entity == -1)
    {
        entity = FindEntityByClassname(-1, "info_survivor_position");
        if (entity == -1)
        {
            ReplyToCommand(client, "[SM] Error: Could not find a spawn entity (info_l4d1_survivor_spawn or info_survivor_position).");
            return Plugin_Handled;
        }
    }

    float origin[3];
    GetEntPropVector(entity, Prop_Send, "m_vecOrigin", origin);

    // Create a fake client, assign to survivors, teleport, and spawn.
    int bot = CreateFakeClient("RL_HoldoutBot");
    if (bot == 0)
    {
        ReplyToCommand(client, "[SM] Error: Could not create fake client. Server may be full.");
        return Plugin_Handled;
    }

    ChangeClientTeam(bot, 2); // 2 = Survivors
    TeleportEntity(bot, origin, NULL_VECTOR, NULL_VECTOR);
    DispatchSpawn(bot);

    // Give the bot a weapon (optional, but helps it survive).
    GivePlayerItem(bot, "weapon_rifle");

    // The engine will leave a permanent bot behind after we kick the fake client.
    CreateTimer(1.0, Timer_KickBot, bot);

    ReplyToCommand(client, "[SM] Spawned a survivor bot at the holdout spawn point.");
    return Plugin_Handled;
}

public Action Timer_KickBot(Handle timer, any bot)
{
    if (IsClientConnected(bot) && IsFakeClient(bot))
    {
        KickClient(bot, "Bot spawned successfully");
    }
    return Plugin_Continue;
}