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

    // MI 任務的充能顯示：recent = START 之後收到的判決 (最舊在前，最多 window 個)，放在 window 個位置的最新端，
    // 較舊的空位不算票。回傳 (左手權重 - 右手權重) / 整個 window 的總權重，-1..1 (正 = 左手領先)。
    // MI 開始時是 0，隨判決累積長大；收滿 window 個以後就等於投票的領先幅度 2 * LeftShare - 1。
    public static float ChargeMargin(int[] recent, int window)
    {
        if (window < 2 || recent.Length == 0) return 0f;
        int k = Mathf.Min(recent.Length, window);
        int first = recent.Length - k;
        float total = 0f, lead = 0f;
        for (int i = 0; i < window; i++)
        {
            float weight = Mathf.Lerp(MinWeight, MaxWeight, (float)i / (window - 1));
            total += weight;
            int j = i - (window - k);  // index in the newest k predictions, < 0 = empty slot
            if (j < 0) continue;
            // left weight rounded as in Weigh, so a full window gives exactly 2 * LeftShare - 1
            lead += recent[first + j] == 1 ? 2f * Mathf.RoundToInt(weight) - weight : -weight;
        }
        return Mathf.Clamp(lead / total, -1f, 1f);
    }

    // 加權後的左手比例 (0..1)；沒有判決時回傳 0.5
    public static float LeftShare(int[] history)
    {
        Weigh(history, out int count1, out float totalWeight);
        if (history.Length == 0 || totalWeight <= 0f || float.IsNaN(totalWeight)) return 0.5f;
        return Mathf.Clamp01(count1 / totalWeight);
    }
}
