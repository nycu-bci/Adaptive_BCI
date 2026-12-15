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
// Screen (Aden's sketch 2026-12-15): a solid white vertical bar in the centre is the fixation point and is
// always on (it replaces the white fixation cross).
// Only the centre stimulus is drawn here; the scene's own background stays visible (no full-screen panel).
// All shapes are solid (no outlines) and the triangles touch the bar. One trial:
//   -> CUE     : white triangle on the cued side of the bar for cueDuration (bar + triangle = white arrow)
//   -> START   : grey triangles on both sides (MI go signal) for miDuration; the side the weighted vote
//                currently leads fills with chargeColor from the bar outwards, fill = |leftShare - 0.5| * 2
//                (empty at 50 / 50, full when all predictions are on that side; nothing shows right / wrong)
//   -> vote    : BrainVote.IsLeft on the last 100 predictions (same rule as AutoSaber) -> CUT / WRONG_CUT
//   -> RESULT  : for resultDuration the DECODED side's triangle and the bar turn the same colour:
//                green = success, red = fail (on a fail the filled triangle points where the decoder went);
//                bar + triangle read as one arrow; the other side stays grey (resultShowOtherSide = false
//                hides it)
//   -> END     : bar only for a random restMin..restMax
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
    public Color barColor = Color.white;                             // solid fixation bar
    public Color cueColor = Color.white;                             // cue triangle
    public Color idleColor = new Color(0.40f, 0.40f, 0.40f, 1f);    // empty triangles during MI / result
    public Color chargeColor = new Color(0.00f, 0.62f, 0.90f, 1f);  // blue charging fill during MI
    public Color successColor = new Color(0.25f, 0.62f, 0.30f, 1f);  // relative luminance ~0.52
    public Color failColor = new Color(1.00f, 0.35f, 0.35f, 1f);     // relative luminance ~0.49
    // sizes in pixels at 1920 x 1080; triangles sit right next to the bar to keep the stimulus near fixation
    public Vector2 barSize = new Vector2(36f, 180f);
    public Vector2 triangleSize = new Vector2(80f, 90f);   // width (bar -> tip) x height
    public float triangleGap = 0f;                          // bar edge -> triangle base (0 = touching)
    public float arrowUpdateInterval = 0.1f;
    public bool resultShowOtherSide = true;

    private TCP_Client tcp;
    private GameManager gm;
    private Image bar;
    private Image[] triBase = new Image[2], triFill = new Image[2];  // index 0 = right, 1 = left (= label coding)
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
        SetCharge(BrainVote.LeftShare(History()));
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

            // cue: white triangle on the cued side only
            ShowOnly(label == 1, label == 0, cueColor);
            Send($"Trial {trial} CUE: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(cueDuration);

            // MI: grey triangles on both sides, charging fill on the leading side
            ShowOnly(true, true, idleColor);
            Send($"Trial {trial} START: {Now()} LABEL: {label} MODE: Task");
            float miStart = Time.realtimeSinceStartup;
            arrowTimer = arrowUpdateInterval;
            showArrow = true;
            while (Time.realtimeSinceStartup - miStart < miDuration) yield return null;

            // vote (same rule as AutoSaber)
            bool left = BrainVote.IsLeft(History());
            bool ok = (left && label == 1) || (!left && label == 0);
            showArrow = false;
            Send($"Trial {trial} {(ok ? "CUT" : "WRONG_CUT")}: {Now()}");
            ShowResult(left ? 1 : 0, ok ? successColor : failColor);
            string resultTs = Now();
            yield return new WaitForSeconds(0.05f);  // separate TCP writes so Python does not receive two markers glued together
            Send($"Trial {trial} RESULT: {resultTs} OK: {(ok ? 1 : 0)}");
            yield return new WaitForSeconds(Mathf.Max(0f, resultDuration - 0.05f));

            // rest: bar only
            ShowOnly(false, false, idleColor);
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
    // solid triangles in one colour on the requested sides, no fill, white bar
    void ShowOnly(bool showLeft, bool showRight, Color c)
    {
        triBase[1].enabled = showLeft;
        triBase[0].enabled = showRight;
        triBase[0].color = triBase[1].color = c;
        triFill[0].enabled = triFill[1].enabled = false;
        bar.color = barColor;
    }

    // leftShare: weighted share of left-hand predictions (0..1). Only the leading side fills, from the bar outwards,
    // by the margin: 50 / 50 -> both empty, all predictions on one side -> full. Ties count as left, as in the vote.
    void SetCharge(float leftShare)
    {
        float margin = Mathf.Abs(leftShare - 0.5f) * 2f;
        int side = leftShare >= 0.5f ? 1 : 0;
        for (int i = 0; i < 2; i++)
        {
            triFill[i].color = chargeColor;
            triFill[i].fillAmount = i == side ? margin : 0f;
            triFill[i].enabled = i == side && margin > 0.005f;
        }
    }

    // decoded side: triangle + bar in the result colour; other side: grey triangle
    void ShowResult(int decodedSide, Color c)
    {
        for (int i = 0; i < 2; i++)
        {
            triBase[i].enabled = resultShowOtherSide && i != decodedSide;
            triBase[i].color = idleColor;
            triFill[i].enabled = i == decodedSide;
            triFill[i].color = c;
            triFill[i].fillAmount = 1f;
        }
        bar.color = c;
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

        int texH = 128;
        int texW = Mathf.Max(8, Mathf.RoundToInt(texH * triangleSize.x / triangleSize.y));
        Sprite triangle = TriangleSprite(texW, texH);

        // bar: one solid rectangle, white as fixation, green / red on the result screen
        bar = NewImage("Bar", canvasObj.transform, null, barColor);
        bar.rectTransform.sizeDelta = barSize;

        // triangles: sprite points right (+x) with its base on the left; the left one is mirrored, so for both
        // sides the base faces the bar and a Horizontal fill from Left grows from the bar towards the tip
        float x = barSize.x / 2f + triangleGap + triangleSize.x / 2f;
        for (int i = 0; i < 2; i++)
        {
            float dir = i == 1 ? -1f : 1f;
            string side = i == 1 ? "Left" : "Right";
            // base (cue / grey) first, so the fill created next is drawn on top of it
            Image b = NewImage(side + "Triangle", canvasObj.transform, triangle, idleColor);
            b.rectTransform.sizeDelta = triangleSize;
            b.rectTransform.anchoredPosition = new Vector2(dir * x, 0f);
            b.rectTransform.localScale = new Vector3(dir, 1f, 1f);
            b.enabled = false;
            triBase[i] = b;

            Image f = NewImage(side + "Fill", canvasObj.transform, triangle, chargeColor);
            f.rectTransform.sizeDelta = triangleSize;
            f.rectTransform.anchoredPosition = new Vector2(dir * x, 0f);
            f.rectTransform.localScale = new Vector3(dir, 1f, 1f);
            f.type = Image.Type.Filled;
            f.fillMethod = Image.FillMethod.Horizontal;
            f.fillOrigin = (int)Image.OriginHorizontal.Left;
            f.fillAmount = 0f;
            f.enabled = false;
            triFill[i] = f;
        }

        GameObject textObj = new GameObject("Info", typeof(RectTransform), typeof(TextMeshProUGUI));
        textObj.transform.SetParent(canvasObj.transform, false);
        infoText = textObj.GetComponent<TextMeshProUGUI>();
        if (TMP_Settings.defaultFontAsset != null) infoText.font = TMP_Settings.defaultFontAsset;
        infoText.fontSize = 48;
        infoText.alignment = TextAlignmentOptions.Center;
        infoText.color = barColor;
        infoText.rectTransform.anchoredPosition = new Vector2(0f, -200f);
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

    // white filled isosceles triangle pointing right (+x): base on the left edge, apex at the middle of the
    // right edge. Antialiased on the slanted edges; the base column is fully opaque, so it meets the bar
    // without a seam.
    static Sprite TriangleSprite(int w, int h)
    {
        Texture2D tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        // slanted edges: from (0, 0) and (0, h) to (w, h / 2); unit normal length for the perpendicular distance
        float half = h / 2f;
        float norm = Mathf.Sqrt(half * half + w * w);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float px = x + 0.5f, py = y + 0.5f;
                float dBase = px;                                                  // distance to the base
                float dSlant = (half * (w - px) - w * Mathf.Abs(py - half)) / norm; // distance to the nearer slanted edge
                float dIn = Mathf.Min(dBase, dSlant);                              // > 0 inside
                float a = Mathf.Clamp01(dIn + 0.5f);
                tex.SetPixel(x, y, new Color(1f, 1f, 1f, a));
            }
        }
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, w, h), new Vector2(0.5f, 0.5f));
    }
}
