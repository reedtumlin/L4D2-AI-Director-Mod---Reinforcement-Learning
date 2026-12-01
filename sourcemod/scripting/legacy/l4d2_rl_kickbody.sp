#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>

public Plugin myinfo = {
    name = "L4D2 RL Bot Kicker",
    author = "RL Project",
    description = "Kicks a survivor bot while leaving its body intact.",
    version = "1.0"
};

public void OnPluginStart()
{
    RegAdminCmd("sm_rl_kickbody", Command_KickBody, ADMFLAG_ROOT, "Kick a survivor bot's client but keep the body.");
}

public Action Command_KickBody(int client, int args)
{
    for (int i = 1; i <= MaxClients; i++) {
        if (IsClientInGame(i) && IsFakeClient(i) && GetClientTeam(i) == 2) { // 2 = Survivors
            KickClient(i, "Body retained");
            ReplyToCommand(client, "[RL] Kicked bot client (index %d). The body remains.", i);
            return Plugin_Handled;
        }
    }
    ReplyToCommand(client, "[RL] No survivor bots found to kick.");
    return Plugin_Handled;
}
