using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

// MI task scene of the biased-feedback experiment (standard calibration, bias and washout runs all use it;
// Python decides which phase a run is, which model is live and whether labels are flipped).
//
// One trial:  fixation cross (always on)
//   -> CUE     : triangle pointing left / right for cueDuration (same colour both sides)
//   -> START   : MI for miDuration, centre arrow shows the weighted share of the live predictions (no colour for right / wrong)
//   -> vote    : BrainVote.IsLeft on the last 100 predictions (same rule as AutoSaber) -> CUT / WRONG_CUT
//   -> RESULT  : circle for resultDuration, green = success, red = fail (same size, similar luminance)
//   -> END     : cross only for a random restMin..restMax
// Markers to Python (Unity clock, unix seconds):
//   Trial N CUE: t LABEL: x | Trial N START: t LABEL: x MODE: Task | Trial N CUT|WRONG_CUT: t | Trial N RESULT: t OK: 0/1
//   Trial N END: t LABEL: x ; once per run: TASK_ORDER: seed=S 0,1,...
// LABEL / predictions: 0 = right hand, 1 = left hand. START = MI onset, so Python's training window (START + 0..4 s) is the MI period.
// Everything on screen is created by this script; the scene only needs this component plus the existing
// TCP_Client, GameManager and SceneLoaderManager objects.
public class MITaskController : MonoBehaviour
{
    [Header("Trials")]
    public int trialsPerHand = 24;
    public int maxSameInRow = 3;

    [Header("Timing (seconds)")]
    public float startDelay = 3f;      // cross only before the first trial
    public float cueDuration = 1f;
    public float miDuration = 4f;      // START -> vote; keep at 4 (Python trains on START + 0..4 s)
    public float resultDuration = 1f;
    public float restMin = 2f;
    public float restMax = 3f;
    public float endDelay = 3f;        // after the last trial, then back to the lobby
    public bool autoReturnToLobby = true;

    [Header("Look")]
    public Color backgroundColor = new Color(0.12f, 0.12f, 0.12f, 1f);
    public Color fixationColor = new Color(0.9f, 0.9f, 0.9f, 1f);
    public Color cueColor = new Color(0.75f, 0.75f, 0.75f, 1f);
    public Color arrowColor = new Color(0.8f, 0.8f, 0.8f, 1f);
    public Color successColor = new Color(0.25f, 0.62f, 0.30f, 1f);  // relative luminance ~0.52
    public Color failColor = new Color(1.00f, 0.35f, 0.35f, 1f);     // relative luminance ~0.49
    public float arrowMaxLength = 420f;  // pixels at 1920 x 1080 when every prediction is on one side
    public float arrowThickness = 26f;
    public float cueSize = 150f;
    public float resultSize = 150f;
    public float arrowUpdateInterval = 0.1f;

    private TCP_Client tcp;
    private GameManager gm;
    private RectTransform cueRect, arrowBar, arrowHead;
    private Image cueImage, arrowBarImage, arrowHeadImage, resultImage;
    private GameObject arrowRoot;
    private TextMeshProUGUI infoText;
    private bool paused = false;
    private bool showArrow = false;
    private float arrowTimer = 0f;
    private System.Random rng;
    private List<int> order;
    private int seed;

    void Start()
    {
        tcp = TCP_Client.instance;
        gm = GameManager.instance;
        if (gm != null)
        {
            gm.onGameStopCallback += Pause;   // ESC (GameManager.TogglePause) -> stop before the next trial
            gm.onGameStartCallback += Resume;
        }
        BuildScreen();
        seed = Environment.TickCount & 0x7fffffff;
        rng = new System.Random(seed);
        order = MakeOrder(trialsPerHand, maxSameInRow, rng);
        StartCoroutine(RunTask());
    }

    void OnDestroy()
    {
        if (gm != null)
        {
            gm.onGameStopCallback -= Pause;
            gm.onGameStartCallback -= Resume;
        }
    }

    void Pause() { paused = true; }
    void Resume() { paused = false; }

    void Update()
    {
        if (!showArrow) return;
        arrowTimer += Time.deltaTime;
        if (arrowTimer < arrowUpdateInterval) return;
        arrowTimer = 0f;
        SetArrow(BrainVote.LeftShare(History()));
    }

    // ---------------- trial order ----------------
    // 24 left + 24 right, shuffled, at most maxSameInRow in a row (rejection sampling, then a constructive fallback)
    public static List<int> MakeOrder(int perHand, int maxRun, System.Random r)
    {
        for (int attempt = 0; attempt < 10000; attempt++)
        {
            var list = new List<int>();
            for (int i = 0; i < perHand; i++) { list.Add(0); list.Add(1); }
            for (int i = list.Count - 1; i > 0; i--)
            {
                int j = r.Next(i + 1);
                int t = list[i]; list[i] = list[j]; list[j] = t;
            }
            if (MaxRun(list) <= maxRun) return list;
        }
        var alt = new List<int>();
        for (int i = 0; i < perHand; i++) { alt.Add(i % 2); alt.Add(1 - i % 2); }
        return alt;
    }

    static int MaxRun(List<int> list)
    {
        int best = 0, run = 0;
        for (int i = 0; i < list.Count; i++)
        {
            run = (i > 0 && list[i] == list[i - 1]) ? run + 1 : 1;
            if (run > best) best = run;
        }
        return best;
    }

    // ---------------- task ----------------
    IEnumerator RunTask()
    {
        Send($"TASK_ORDER: seed={seed} " + string.Join(",", order));
        yield return new WaitForSeconds(startDelay);
        for (int trial = 0; trial < order.Count; trial++)
        {
            while (paused) yield return null;
            int label = order[trial];

            // cue
            cueRect.localScale = new Vector3(label == 1 ? -1f : 1f, 1f, 1f);  // sprite points right; mirrored for left
            cueImage.enabled = true;
            Send($"Trial {trial} CUE: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(cueDuration);

            // MI
            cueImage.enabled = false;
            Send($"Trial {trial} START: {Now()} LABEL: {label} MODE: Task");
            float miStart = Time.realtimeSinceStartup;
            arrowTimer = arrowUpdateInterval;
            showArrow = true;
            while (Time.realtimeSinceStartup - miStart < miDuration) yield return null;

            // vote (same rule as AutoSaber)
            bool left = BrainVote.IsLeft(History());
            bool ok = (left && label == 1) || (!left && label == 0);
            showArrow = false;
            arrowRoot.SetActive(false);
            Send($"Trial {trial} {(ok ? "CUT" : "WRONG_CUT")}: {Now()}");
            resultImage.color = ok ? successColor : failColor;
            resultImage.enabled = true;
            string resultTs = Now();
            yield return new WaitForSeconds(0.05f);  // separate TCP writes so Python does not receive two markers glued together
            Send($"Trial {trial} RESULT: {resultTs} OK: {(ok ? 1 : 0)}");
            yield return new WaitForSeconds(Mathf.Max(0f, resultDuration - 0.05f));

            // rest
            resultImage.enabled = false;
            Send($"Trial {trial} END: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(Mathf.Lerp(restMin, restMax, (float)rng.NextDouble()));
        }
        infoText.text = "Done";
        infoText.enabled = true;
        yield return new WaitForSeconds(endDelay);
        if (autoReturnToLobby && SceneLoaderManager.instance != null) SceneLoaderManager.instance.LoadLobbyScene();
    }

    int[] History()
    {
        if (tcp == null) return new int[0];
        lock (tcp.valueHistory) { return tcp.valueHistory.ToArray(); }
    }

    void Send(string msg)
    {
        if (tcp != null) tcp.send_string_to_python(msg);
        Debug.Log("[MITask] " + msg);
    }

    static string Now()
    {
        return Timer.GetUnixTimestamp().ToString("F3", System.Globalization.CultureInfo.InvariantCulture);
    }

    // ---------------- screen ----------------
    // leftShare: weighted share of left-hand predictions (0..1). The arrow points to the larger side;
    // its length grows with the margin: 50 / 50 -> no arrow, all predictions on one side -> arrowMaxLength.
    void SetArrow(float leftShare)
    {
        float margin = Mathf.Abs(leftShare - 0.5f) * 2f;
        float dir = leftShare >= 0.5f ? -1f : 1f;  // same tie rule as the vote: ties go left
        float len = margin * arrowMaxLength;
        arrowRoot.SetActive(len > 1f);
        arrowBar.sizeDelta = new Vector2(len, arrowThickness);
        arrowBar.anchoredPosition = new Vector2(dir * len / 2f, 0f);
        arrowHead.anchoredPosition = new Vector2(dir * (len + arrowThickness * 0.9f), 0f);
        arrowHead.localScale = new Vector3(dir, 1f, 1f);
    }

    void BuildScreen()
    {
        GameObject canvasObj = new GameObject("MITaskCanvas", typeof(Canvas), typeof(CanvasScaler));
        canvasObj.transform.SetParent(transform, false);
        Canvas canvas = canvasObj.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        canvas.sortingOrder = 500;  // above the scene, below TCP_Client's connection label (1000)
        CanvasScaler scaler = canvasObj.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;

        Image bg = NewImage("Background", canvasObj.transform, null, backgroundColor);
        RectTransform bgRect = bg.rectTransform;
        bgRect.anchorMin = Vector2.zero; bgRect.anchorMax = Vector2.one;
        bgRect.offsetMin = bgRect.offsetMax = Vector2.zero;

        Sprite triangle = TriangleSprite(64);
        Sprite circle = CircleSprite(128);

        resultImage = NewImage("Result", canvasObj.transform, circle, successColor);
        resultImage.rectTransform.sizeDelta = new Vector2(resultSize, resultSize);
        resultImage.enabled = false;

        cueImage = NewImage("Cue", canvasObj.transform, triangle, cueColor);
        cueRect = cueImage.rectTransform;
        cueRect.sizeDelta = new Vector2(cueSize, cueSize);
        cueImage.enabled = false;

        arrowRoot = new GameObject("Arrow", typeof(RectTransform));
        arrowRoot.transform.SetParent(canvasObj.transform, false);
        arrowBarImage = NewImage("Bar", arrowRoot.transform, null, arrowColor);
        arrowBar = arrowBarImage.rectTransform;
        arrowHeadImage = NewImage("Head", arrowRoot.transform, triangle, arrowColor);
        arrowHead = arrowHeadImage.rectTransform;
        arrowHead.sizeDelta = new Vector2(arrowThickness * 1.8f, arrowThickness * 2.4f);
        arrowRoot.SetActive(false);

        // fixation cross on top of everything
        Image h = NewImage("FixationH", canvasObj.transform, null, fixationColor);
        h.rectTransform.sizeDelta = new Vector2(60f, 8f);
        Image v = NewImage("FixationV", canvasObj.transform, null, fixationColor);
        v.rectTransform.sizeDelta = new Vector2(8f, 60f);

        GameObject textObj = new GameObject("Info", typeof(RectTransform), typeof(TextMeshProUGUI));
        textObj.transform.SetParent(canvasObj.transform, false);
        infoText = textObj.GetComponent<TextMeshProUGUI>();
        if (TMP_Settings.defaultFontAsset != null) infoText.font = TMP_Settings.defaultFontAsset;
        infoText.fontSize = 48;
        infoText.alignment = TextAlignmentOptions.Center;
        infoText.color = fixationColor;
        infoText.rectTransform.anchoredPosition = new Vector2(0f, -160f);
        infoText.rectTransform.sizeDelta = new Vector2(800f, 100f);
        infoText.enabled = false;
    }

    static Image NewImage(string name, Transform parent, Sprite sprite, Color color)
    {
        GameObject go = new GameObject(name, typeof(RectTransform), typeof(Image));
        go.transform.SetParent(parent, false);
        Image img = go.GetComponent<Image>();
        img.sprite = sprite;
        img.color = color;
        img.raycastTarget = false;
        RectTransform rt = img.rectTransform;
        rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0.5f, 0.5f);
        rt.anchoredPosition = Vector2.zero;
        return img;
    }

    // white isosceles triangle pointing right (+x), antialiased edges
    static Sprite TriangleSprite(int size)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float px = (x + 0.5f) / size, py = (y + 0.5f) / size;
                float half = 0.5f * (1f - px);           // half height of the triangle at this x
                float d = half - Mathf.Abs(py - 0.5f);    // > 0 inside
                float a = Mathf.Clamp01(d * size + 0.5f);
                tex.SetPixel(x, y, new Color(1f, 1f, 1f, a));
            }
        }
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f));
    }

    static Sprite CircleSprite(int size)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        float r = size / 2f;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float d = Vector2.Distance(new Vector2(x + 0.5f, y + 0.5f), new Vector2(r, r));
                tex.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.Clamp01(r - d)));
            }
        }
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f));
    }
}
