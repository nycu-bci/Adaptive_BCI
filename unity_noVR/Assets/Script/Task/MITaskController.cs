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
// All shapes are solid (no outlines) and the triangles touch the bar. The look follows the sabers: white, blue,
// green and red shapes glow (soft halo in their own colour); the grey triangles do not. Colours follow the
// role, not the side (left and right look the same). One trial:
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
// TCP_Client, GameManager and SceneLoaderManager objects. In edit mode it draws the screen chosen in
// previewScreen (not saved in the scene), so colours, sizes and glow can be tuned in the Inspector.
[ExecuteAlways]  // edit mode: draws one preview screen (see previewScreen); the task itself runs only in Play
public class MITaskController : MonoBehaviour
{
    public enum PreviewScreen { Rest, Cue, MI, Success, Fail }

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
    public Color chargeColor = new Color(0.00f, 0.75f, 1.00f, 1f);  // saber blue charging fill during MI
    public Color successColor = new Color(0.25f, 0.62f, 0.30f, 1f);  // relative luminance ~0.52
    public Color failColor = new Color(1.00f, 0.35f, 0.35f, 1f);     // relative luminance ~0.49
    // sizes in pixels at 1920 x 1080; triangles sit right next to the bar to keep the stimulus near fixation
    public Vector2 barSize = new Vector2(36f, 180f);
    public Vector2 triangleSize = new Vector2(80f, 90f);   // width (bar -> tip) x height
    public float triangleGap = 0f;                          // bar edge -> triangle base (0 = touching)
    public float arrowUpdateInterval = 0.1f;
    public bool resultShowOtherSide = true;

    [Header("Glow (saber look)")]
    public bool glow = true;
    public float glowRadius = 10f;                // halo width in pixels at 1920 x 1080
    [Range(0f, 1f)] public float glowStrength = 0.35f;  // halo opacity next to the shape

    [Header("Edit-mode preview (not used in Play)")]
    public PreviewScreen previewScreen = PreviewScreen.MI;
    public bool previewLeft = true;                    // cue side / decoded side shown in the preview
    [Range(0f, 1f)] public float previewCharge = 0.4f;  // fill of the leading side in the MI preview

    private TCP_Client tcp;
    private GameManager gm;
    private Image bar, barHalo;
    // index 0 = right, 1 = left (= label coding)
    private Image[] triBase = new Image[2], triFill = new Image[2], baseHalo = new Image[2], fillHalo = new Image[2];
    private TextMeshProUGUI infoText;
    private bool paused = false;
    private bool showArrow = false;
    private float arrowTimer = 0f;
    private System.Random rng;
    private List<int> order;
    private int seed;
    private GameObject canvasObj;
    private readonly List<UnityEngine.Object> generated = new List<UnityEngine.Object>();  // textures / sprites

    void Start()
    {
        if (!Application.isPlaying) return;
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
        if (Application.isPlaying)
            foreach (UnityEngine.Object o in generated)
                if (o != null) Destroy(o);
        if (gm != null)
        {
            gm.onGameStopCallback -= Pause;
            gm.onGameStartCallback -= Resume;
        }
    }

    // ---------------- edit-mode preview ----------------
    // Nothing here is saved in the scene (HideFlags.DontSave); Play mode builds the real screen in Start.
    void OnEnable()
    {
        if (!Application.isPlaying) BuildPreview();
    }

    void OnDisable()
    {
        if (!Application.isPlaying) ClearScreen();
    }

#if UNITY_EDITOR
    void OnValidate()
    {
        // objects cannot be created inside OnValidate: rebuild right after it (Inspector edits show at once)
        UnityEditor.EditorApplication.delayCall += () =>
        {
            if (this != null && isActiveAndEnabled && !Application.isPlaying) BuildPreview();
        };
    }
#endif

    void BuildPreview()
    {
        ClearScreen();
        BuildScreen();
        foreach (Transform t in canvasObj.GetComponentsInChildren<Transform>(true))
            t.gameObject.hideFlags = HideFlags.DontSave;
        int side = previewLeft ? 1 : 0;
        switch (previewScreen)
        {
            case PreviewScreen.Rest: ShowOnly(false, false, idleColor, false); break;
            case PreviewScreen.Cue: ShowOnly(previewLeft, !previewLeft, cueColor, true); break;
            case PreviewScreen.MI:
                ShowOnly(true, true, idleColor, false);
                SetCharge(previewLeft ? 0.5f + previewCharge / 2f : 0.5f - previewCharge / 2f);
                break;
            case PreviewScreen.Success: ShowResult(side, successColor); break;
            case PreviewScreen.Fail: ShowResult(side, failColor); break;
        }
    }

    void ClearScreen()
    {
        if (canvasObj != null) DestroyImmediate(canvasObj);
        foreach (UnityEngine.Object o in generated)
            if (o != null) DestroyImmediate(o);
        generated.Clear();
        canvasObj = null;
    }

    // remember a generated sprite + texture so they are destroyed with the screen
    Sprite Keep(Sprite sprite)
    {
        if (!Application.isPlaying) sprite.texture.hideFlags = sprite.hideFlags = HideFlags.DontSave;
        generated.Add(sprite.texture);
        generated.Add(sprite);
        return sprite;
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
            ShowOnly(label == 1, label == 0, cueColor, true);
            Send($"Trial {trial} CUE: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(cueDuration);

            // MI: grey triangles on both sides, charging fill on the leading side
            ShowOnly(true, true, idleColor, false);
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
            ShowOnly(false, false, idleColor, false);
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
    // Every shape has a halo behind it (the saber-like glow) in the shape's colour at alpha glowStrength.
    void Paint(Image shape, Image halo, bool on, Color c, bool glowing)
    {
        shape.enabled = on;
        shape.color = c;
        halo.enabled = on && glowing && glow;
        halo.color = new Color(c.r, c.g, c.b, glowStrength);
    }

    // fill = part of triangle i from the bar outwards; its halo is cut at the same place
    void SetFill(int i, float fill)
    {
        triFill[i].fillAmount = fill;
        float w = triangleSize.x;
        fillHalo[i].fillAmount = fill >= 1f ? 1f : (glowRadius + fill * w) / (w + 2f * glowRadius);
    }

    // triangles in one colour on the requested sides (glowing white cue, or plain grey), no fill, white bar
    void ShowOnly(bool showLeft, bool showRight, Color c, bool glowing)
    {
        Paint(triBase[1], baseHalo[1], showLeft, c, glowing);
        Paint(triBase[0], baseHalo[0], showRight, c, glowing);
        for (int i = 0; i < 2; i++) Paint(triFill[i], fillHalo[i], false, chargeColor, true);
        Paint(bar, barHalo, true, barColor, true);
    }

    // leftShare: weighted share of left-hand predictions (0..1). Only the leading side fills, from the bar outwards,
    // by the margin: 50 / 50 -> both empty, all predictions on one side -> full. Ties count as left, as in the vote.
    void SetCharge(float leftShare)
    {
        float margin = Mathf.Abs(leftShare - 0.5f) * 2f;
        int side = leftShare >= 0.5f ? 1 : 0;
        for (int i = 0; i < 2; i++)
        {
            Paint(triFill[i], fillHalo[i], i == side && margin > 0.005f, chargeColor, true);
            SetFill(i, i == side ? margin : 0f);
        }
    }

    // decoded side: triangle + bar in the result colour; other side: grey triangle
    void ShowResult(int decodedSide, Color c)
    {
        for (int i = 0; i < 2; i++)
        {
            Paint(triBase[i], baseHalo[i], resultShowOtherSide && i != decodedSide, idleColor, false);
            Paint(triFill[i], fillHalo[i], i == decodedSide, c, true);
            SetFill(i, 1f);
        }
        Paint(bar, barHalo, true, c, true);
    }

    void BuildScreen()
    {
        canvasObj = new GameObject("MITaskCanvas", typeof(Canvas), typeof(CanvasScaler));
        canvasObj.transform.SetParent(transform, false);
        Canvas canvas = canvasObj.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        canvas.sortingOrder = 500;  // above the scene, below TCP_Client's connection label (1000)
        CanvasScaler scaler = canvasObj.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        Transform root = canvasObj.transform;

        int texH = 128;
        int texW = Mathf.Max(8, Mathf.RoundToInt(texH * triangleSize.x / triangleSize.y));
        Sprite triangle = Keep(TriangleSprite(texW, texH));
        Sprite barGlow = Keep(HaloSprite(barSize, glowRadius, false));
        Sprite triangleGlow = Keep(HaloSprite(triangleSize, glowRadius, true));
        Vector2 pad = 2f * glowRadius * Vector2.one;

        // triangles: sprite points right (+x) with its base on the left; the left one is mirrored, so for both
        // sides the base faces the bar and a Horizontal fill from Left grows from the bar towards the tip.
        // Draw order = creation order: all halos, then the bar, then each side's base (cue / grey) and fill.
        float x = barSize.x / 2f + triangleGap + triangleSize.x / 2f;
        barHalo = NewImage("BarGlow", root, barGlow, barColor);
        barHalo.rectTransform.sizeDelta = barSize + pad;
        for (int i = 0; i < 2; i++)
        {
            string side = i == 1 ? "Left" : "Right";
            float dir = i == 1 ? -1f : 1f;
            baseHalo[i] = NewTriangle(side + "TriangleGlow", root, triangleGlow, triangleSize + pad, dir, x, false);
            fillHalo[i] = NewTriangle(side + "FillGlow", root, triangleGlow, triangleSize + pad, dir, x, true);
        }
        bar = NewImage("Bar", root, null, barColor);
        bar.rectTransform.sizeDelta = barSize;
        for (int i = 0; i < 2; i++)
        {
            string side = i == 1 ? "Left" : "Right";
            float dir = i == 1 ? -1f : 1f;
            triBase[i] = NewTriangle(side + "Triangle", root, triangle, triangleSize, dir, x, false);
            triFill[i] = NewTriangle(side + "Fill", root, triangle, triangleSize, dir, x, true);
        }

        GameObject textObj = new GameObject("Info", typeof(RectTransform), typeof(TextMeshProUGUI));
        textObj.transform.SetParent(root, false);
        infoText = textObj.GetComponent<TextMeshProUGUI>();
        if (TMP_Settings.defaultFontAsset != null) infoText.font = TMP_Settings.defaultFontAsset;
        infoText.fontSize = 48;
        infoText.alignment = TextAlignmentOptions.Center;
        infoText.color = barColor;
        infoText.rectTransform.anchoredPosition = new Vector2(0f, -200f);
        infoText.rectTransform.sizeDelta = new Vector2(800f, 100f);
        infoText.enabled = false;
    }

    // hidden triangle image on one side (dir -1 = left, mirrored); filled = Horizontal fill from the bar outwards
    static Image NewTriangle(string name, Transform parent, Sprite sprite, Vector2 size, float dir, float x, bool filled)
    {
        Image img = NewImage(name, parent, sprite, Color.white);
        img.rectTransform.sizeDelta = size;
        img.rectTransform.anchoredPosition = new Vector2(dir * x, 0f);
        img.rectTransform.localScale = new Vector3(dir, 1f, 1f);
        if (filled)
        {
            img.type = Image.Type.Filled;
            img.fillMethod = Image.FillMethod.Horizontal;
            img.fillOrigin = (int)Image.OriginHorizontal.Left;
            img.fillAmount = 0f;
        }
        img.enabled = false;
        return img;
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

    // soft halo for the glow: alpha 1 on the shape, Gaussian fall-off outside it (sigma = radius / 2). The shape
    // (a rectangle, or a right-pointing triangle like TriangleSprite) of `size` sits `radius` in from every edge.
    static Sprite HaloSprite(Vector2 size, float radius, bool triangle)
    {
        int w = Mathf.CeilToInt(size.x + 2f * radius), h = Mathf.CeilToInt(size.y + 2f * radius);
        Texture2D tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        Vector2 lo = new Vector2(radius, radius), hi = lo + size;
        Vector2 a = lo, b = new Vector2(lo.x, hi.y), c = new Vector2(hi.x, (lo.y + hi.y) / 2f);
        float sigma = Mathf.Max(1f, radius / 2f);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                Vector2 p = new Vector2(x + 0.5f, y + 0.5f);
                float d = triangle ? OutsideTriangle(p, a, b, c) : OutsideRect(p, lo, hi);
                tex.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.Exp(-0.5f * (d / sigma) * (d / sigma))));
            }
        }
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, w, h), new Vector2(0.5f, 0.5f));
    }

    // 0 inside the rectangle lo..hi, else the distance to it
    static float OutsideRect(Vector2 p, Vector2 lo, Vector2 hi)
    {
        float dx = Mathf.Max(Mathf.Max(lo.x - p.x, p.x - hi.x), 0f);
        float dy = Mathf.Max(Mathf.Max(lo.y - p.y, p.y - hi.y), 0f);
        return Mathf.Sqrt(dx * dx + dy * dy);
    }

    // 0 inside the triangle abc, else the distance to its nearest edge
    static float OutsideTriangle(Vector2 p, Vector2 a, Vector2 b, Vector2 c)
    {
        float s1 = Cross(b - a, p - a), s2 = Cross(c - b, p - b), s3 = Cross(a - c, p - c);
        if ((s1 >= 0f && s2 >= 0f && s3 >= 0f) || (s1 <= 0f && s2 <= 0f && s3 <= 0f)) return 0f;
        return Mathf.Min(SegmentDistance(p, a, b), Mathf.Min(SegmentDistance(p, b, c), SegmentDistance(p, c, a)));
    }

    static float Cross(Vector2 u, Vector2 v)
    {
        return u.x * v.y - u.y * v.x;
    }

    static float SegmentDistance(Vector2 p, Vector2 a, Vector2 b)
    {
        Vector2 ab = b - a;
        float t = Mathf.Clamp01(Vector2.Dot(p - a, ab) / Vector2.Dot(ab, ab));
        return (p - (a + t * ab)).magnitude;
    }
}
