using UnityEngine;

// Unity 端的腦波投票規則 (AutoSaber 與 MI 任務共用同一份)：
// 最近 Config.PredictionHistoryLength (100) 個判決，權重由舊到新線性 1 -> 5，
// 判決 1 (左手) 的權重先四捨五入再加總；加權的左手數 >= 總權重一半 -> 左手。
// Python 的 trial_scoring.unity_vote 是這段程式的複製，兩邊要一起改。
public static class BrainVote
{
    public const float MinWeight = 1f;  // 最舊判決的權重
    public const float MaxWeight = 5f;  // 最新判決的權重

    // history: 0 = 右手, 1 = 左手，最舊的在前。回傳加權後的左手數 count1 與總權重 totalWeight
    public static void Weigh(int[] history, out int count1, out float totalWeight)
    {
        count1 = 0;
        totalWeight = 0f;
        int n = history.Length;
        for (int i = 0; i < n; i++)
        {
            float tt = (float)i / (n - 1);
            float weight = Mathf.Lerp(MinWeight, MaxWeight, tt);
            totalWeight += weight;
            if (history[i] == 1)
                count1 += Mathf.RoundToInt(weight);
        }
    }

    // true = 投票結果是左手
    public static bool IsLeft(int[] history)
    {
        Weigh(history, out int count1, out float totalWeight);
        return count1 >= totalWeight / 2f;
    }

    // 加權後的左手比例 (0..1)，充能箭頭用；沒有判決時回傳 0.5
    public static float LeftShare(int[] history)
    {
        Weigh(history, out int count1, out float totalWeight);
        if (history.Length == 0 || totalWeight <= 0f || float.IsNaN(totalWeight)) return 0.5f;
        return Mathf.Clamp01(count1 / totalWeight);
    }
}
