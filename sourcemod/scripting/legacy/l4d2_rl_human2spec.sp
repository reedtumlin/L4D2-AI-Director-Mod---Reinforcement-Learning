#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>

public Plugin myinfo = {
    name = "L4D2 RL Human to Spec",
    author = "RL Project",
    description = "Forces human players to spectator mode while keeping their body.",
    version = "1.0"
};

public void OnPluginStart()
{
    RegAdminCmd("sm_rl_human2spec", Command_Human2Spec, ADMFLAG_ROOT, "Moves humans to spectator.");
}

public Action Command_Human2Spec(int client, int args)
{
    for (int i = 1; i <= MaxClients; i++)
    {
        if (IsClientInGame(i) && !IsFakeClient(i))
        {
            ChangeClientTeam(i, 1); // 1 = Spectator
            ReplyToCommand(client, "[RL] Moved human to spectator mode.");
        }
    }
    return Plugin_Handled;
}
