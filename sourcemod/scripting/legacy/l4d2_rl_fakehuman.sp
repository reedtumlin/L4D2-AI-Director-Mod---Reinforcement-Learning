#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>

public Plugin myinfo = {
    name = "L4D2 RL Fake Human",
    author = "RL Project",
    description = "Creates a fake human survivor to kickstart L4B2 AI.",
    version = "1.0"
};

public void OnPluginStart()
{
    RegAdminCmd("sm_rl_fakehuman", Command_FakeHuman, ADMFLAG_ROOT, "Spawn a fake human survivor.");
    RegAdminCmd("sm_rl_kickfakehuman", Command_KickFakeHuman, ADMFLAG_ROOT, "Kick the fake human survivor.");
}

public Action Command_FakeHuman(int client, int args)
{
    int bot = CreateFakeClient("RL_Human");
    if (bot == 0) {
        ReplyToCommand(client, "[RL] CreateFakeClient failed.");
        return Plugin_Handled;
    }

    ChangeClientTeam(bot, 2); // Survivors
    DispatchSpawn(bot);

    ReplyToCommand(client, "[RL] Spawned fake human 'RL_Human' (client %d)", bot);
    return Plugin_Handled;
}

public Action Command_KickFakeHuman(int client, int args)
{
    for (int i = 1; i <= MaxClients; i++) {
        if (IsClientInGame(i) && IsFakeClient(i)) {
            char name[64];
            GetClientName(i, name, sizeof(name));
            if (StrEqual(name, "RL_Human")) {
                KickClient(i, "Fake human no longer needed");
                ReplyToCommand(client, "[RL] Kicked fake human (client %d).", i);
                return Plugin_Handled;
            }
        }
    }
    ReplyToCommand(client, "[RL] No fake human found.");
    return Plugin_Handled;
}
