import pyrealsense2 as rs        # Bibliothek fuer die Intel RealSense Kamera
import numpy as np               # Fuer mathematische Berechnungen und Matrix-Operationen
import cv2                       # OpenCV fuer Bildverarbeitung (ArUco, Zeichnen, Filter)
import math                      # Standard Mathe-Funktionen
import time                      # Fuer Zeitmessung und Pausen
import paho.mqtt.client as mqtt  # Client fuer das MQTT-Protokoll
import heapq                     # Fuer die Priority-Queue im A*-Algorithmus
from ultralytics import YOLO     # KI-Modell fuer Objekterkennung

# =====================================================
# 1. KONFIGURATION & KONSTANTEN
# =====================================================

# IDs der ArUco-Marker (Auto und Ziel)
VEHICLE_ID = 4    
TARGET_ID = 1     

# Schwellenwerte fuer die Bewegungslogik
ANGLE_THRESHOLD = 15      # max Winkel-Abweichung in Grad ohne lenken
DISTANCE_THRESHOLD = 40   # min Distanz zum Auto oder zum naechsten Wegpunkt
GRID_SIZE = 40            # Groesse einer Kachel im Raster fuer die Pfadplanung (in Pixeln)

# MQTT-Verbindungsdaten (Server-Adresse und Topic fuer Steuerbefehle, Sendeintervall 0,1 Sekunden)
MQTT_BROKER_IP = "85.215.169.239"
MQTT_PORT = 1883
MQTT_TOPIC = "car/cam_vel"
MQTT_PUBLISH_INTERVAL = 0.1 

# Befehle fuer die Autosteuerung
COMMAND_MAP = {
    "STOP": 0, "FAHRE_VOR": 1, "FAHRE_ZURUECK": 2,
    "DREHE_LINKS": 5, "DREHE_RECHTS": 6
}

# KI-Konfiguration
YOLO_MODEL_NAME = "yolov8m.pt" # Das verwendete YOLO-Modell
YOLO_CONFIDENCE = 0.25        # Nur Objekte erkennen, bei denen sich die KI zu 25% sicher ist

# Sicherheitsabstand um detektierte Objekte (in Pixel)
OBSTACLE_PADDING = 60      

# =====================================================
# 2. HILFSFUNKTIONEN
# =====================================================

def is_point_in_box(point, box):
    """
    Prueft, ob ein Punkt (x, y) innerhalb eines Rechtecks (Bounding Box) liegt.
    Nutzen wir, um zu filtern: Wenn das Zentrum des Autos IN einer Box liegt,
    dann IST diese Box das Auto selbst und kein Hindernis.
    """
    if point is None: return False
    px, py = point
    bx1, by1, bx2, by2 = box
    # Pruefung: Ist px zwischen links und rechts UND py zwischen oben und unten?
    return bx1 < px < bx2 and by1 < py < by2

def create_ai_view(image):
    """
    Bereitet das Kamerabild fuer die KI auf, um die Erkennungsrate zu verbessern.
    Es wird der Kontrast verstaerkt und das Bild geschaerft.
    """
    ai_img = image.copy()
    # Umwandlung in LAB-Farbraum (L = Lightness/Helligkeit)
    lab = cv2.cvtColor(ai_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # CLAHE (Contrast Limited Adaptive Histogram Equalization) verbessert den Kontrast lokal
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    # Zurueckwandeln in BGR
    limg = cv2.merge((cl,a,b))
    ai_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # Schaerfungsfilter (Kernel-Operation), um Kanten deutlicher zu machen
    kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
    ai_img = cv2.filter2D(ai_img, -1, kernel)
    return ai_img

def normalize(v):
    """
    Normiert einen Vektor auf die Laenge 1 (Einheitsvektor).
    Wichtig fuer Richtungsberechnungen unabhaengig von der Geschwindigkeit/Distanz.
    """
    n = np.linalg.norm(v)
    return v if n == 0 else v / n

def midpoint(p1, p2):
    """ Berechnet den Mittelpunkt zwischen zwei Koordinaten. """
    return np.array([(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2])

def steering_command(vehicle_top, vehicle_bottom, vehicle_center, target_point):
    """
    Berechnet den Steuerbefehl basierend auf der aktuellen Ausrichtung des Autos
    und der Position des Ziels.
    """
    # 1. Bestimme den Vektor, in den das Auto gerade zeigt (Vorne - Hinten)
    vehicle_dir = normalize(vehicle_top - vehicle_bottom)
    # 2. Bestimme den Vektor zum Ziel (Ziel - Auto_Zentrum)
    target_dir = normalize(target_point - vehicle_center)

    # 3. Berechne den Winkel zwischen Fahrtrichtung und Zielvektor
    dot = np.dot(vehicle_dir, target_dir) # Skalarprodukt
    cross = vehicle_dir[0] * target_dir[1] - vehicle_dir[1] * target_dir[0] # Kreuzprodukt (2D)
    angle = math.degrees(math.atan2(cross, dot)) # Winkel in Grad
    
    # Distanz zum Ziel berechnen
    distance = np.linalg.norm(target_point - vehicle_center)

    cmd_key = "STOP"
    # Logik: Wenn der Winkel zu gross ist -> Drehen. Sonst -> Fahren.
    if abs(angle) > ANGLE_THRESHOLD:
        cmd_key = "DREHE_RECHTS" if angle > 0 else "DREHE_LINKS"
    elif distance > DISTANCE_THRESHOLD:
        cmd_key = "FAHRE_VOR"
    
    # Gibt Befehl, numerischen Code, Winkel und Distanz zurueck
    return cmd_key, COMMAND_MAP[cmd_key], angle, distance

# =====================================================
# 3. PFADPLANUNG (A*)
# =====================================================
class PathPlanner:
    """
    Klasse fuer den A*-Algorithmus. Teilt das Bild in ein grobes Raster (Grid) auf,
    um einen kollisionsfreien Pfad zu berechnen.
    """
    def __init__(self, width, height, grid_size):
        self.width = width
        self.height = height
        self.grid_size = grid_size
        self.cols = width // grid_size  # Anzahl Spalten
        self.rows = height // grid_size # Anzahl Zeilen

    def heuristic(self, a, b):
        """ Schaetzung der Restkosten (hier Luftlinie/Euklidische Distanz) """
        return np.linalg.norm(np.array(a) - np.array(b))

    def get_grid_coords(self, pixel_coords):
        """ Konvertiert Pixel-Koordinaten (z.B. 640, 360) in Grid-Koordinaten (z.B. 16, 9) """
        x, y = pixel_coords
        return int(x // self.grid_size), int(y // self.grid_size)

    def get_pixel_coords(self, grid_coords):
        """ Konvertiert Grid-Koordinaten zurueck in den Mittelpunkt der Pixel-Kachel """
        gx, gy = grid_coords
        return int(gx * self.grid_size + self.grid_size / 2), int(gy * self.grid_size + self.grid_size / 2)

    def plan(self, start_px, end_px, obstacle_boxes, vehicle_center):
        """
        Fuehrt die eigentliche Pfadberechnung durch.
        1. Erstellt ein leeres Grid.
        2. Markiert Hindernisse (inkl. Padding) als "belegt"
        3. Fuehrt A* aus, um den Weg von Start zu Ziel zu finden.
        """
        start = self.get_grid_coords(start_px)
        end = self.get_grid_coords(end_px)
        
        # Grid initialisieren (0 = frei, 1 = Hindernis)
        grid = np.zeros((self.rows, self.cols))
        
        for (x1, y1, x2, y2) in obstacle_boxes:
            # Hier wird die Bounding Box kuenstlich aufgeblasen (Padding)
            # Das sorgt dafuer, dass der Pfadplaner einen Sicherheitsabstand einhaelt.
            x1 = max(0, x1 - OBSTACLE_PADDING)
            y1 = max(0, y1 - OBSTACLE_PADDING)
            x2 = min(self.width, x2 + OBSTACLE_PADDING)
            y2 = min(self.height, y2 + OBSTACLE_PADDING)
            
            # Umrechnung der aufgeblasenen Box in Grid-Zellen
            gx1, gy1 = self.get_grid_coords((x1, y1))
            gx2, gy2 = self.get_grid_coords((x2, y2))
            
            # Markiere diesen Bereich im Grid als blockiert
            grid[gy1 : gy2+1, gx1 : gx2+1] = 1

        # Sicherstellen, dass die aktuelle Position des Autos immer "frei" ist,
        # damit der Algorithmus nicht denkt, das Auto stecke in einer Wand fest.
        v_gx, v_gy = self.get_grid_coords(vehicle_center)
        safe_r = 1 
        grid[max(0, v_gy-safe_r):min(self.rows, v_gy+safe_r+1), 
             max(0, v_gx-safe_r):min(self.cols, v_gx+safe_r+1)] = 0

        # --- Start des A* Algorithmus ---
        open_set = [] # Liste der zu pruefenden Knoten
        heapq.heappush(open_set, (0, start))
        came_from = {} # Um den Pfad spaeter rueckwaerts zu rekonstruieren
        
        # Kosten vom Startknoten aus
        g_score = {start: 0}
        # Geschaetzte Gesamtkosten (G + Heuristik)
        f_score = {start: self.heuristic(start, end)}

        while open_set:
            # Nimm den Knoten mit dem niedrigsten f_score
            current = heapq.heappop(open_set)[1]
            
            if current == end:
                return self.reconstruct_path(came_from, current)

            # Pruefe alle 8 Nachbarn (horizontal, vertikal, diagonal)
            neighbors = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            for dx, dy in neighbors:
                neighbor = (current[0] + dx, current[1] + dy)
                
                # Pruefen: Ist Nachbar im Grid? Ist er kein Hindernis?
                if 0 <= neighbor[0] < self.cols and 0 <= neighbor[1] < self.rows:
                    if grid[neighbor[1]][neighbor[0]] == 1: continue 
                    
                    dist = math.sqrt(dx**2 + dy**2) # Distanz zum Nachbarn (1 oder 1.41)
                    tentative_g = g_score[current] + dist

                    # Wenn dieser Weg zum Nachbarn besser ist als ein bekannter Weg
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score[neighbor] = tentative_g + self.heuristic(neighbor, end)
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        # Kein Pfad gefunden
        return None

    def reconstruct_path(self, came_from, current):
        """ Baut den Pfad vom Ziel zurueck zum Start auf und dreht ihn um. """
        path = [self.get_pixel_coords(current)]
        while current in came_from:
            current = came_from[current]
            path.append(self.get_pixel_coords(current))
        path.reverse()
        return path

# =====================================================
# 4. HAUPTPROGRAMM (MAIN)
# =====================================================

def main():
    print(f"Lade YOLO Modell ({YOLO_MODEL_NAME})...")
    model = YOLO(YOLO_MODEL_NAME) # Laedt das neuronale Netz
    print("Modell bereit.")

    # MQTT Client initialisieren und im Hintergrund verbinden
    mqtt_client = mqtt.Client(client_id="pc_controller")
    mqtt_client.connect(MQTT_BROKER_IP, MQTT_PORT, keepalive=60)
    mqtt_client.loop_start() # Startet den Netzwerk-Thread

    # RealSense Kamera starten
    pipeline = rs.pipeline()
    config = rs.config()
    # Farb-Stream (1280x720 Pixel, RGB-Format, 30 fps) 
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipeline.start(config)

    # ArUco Marker Setup (Sammlung fuer 4x4 Marker (IDs 0-49)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    try:
        # Neuere OpenCV Versionen nutzen ArucoDetector Klasse
        detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    except AttributeError:
        detector = None
        print("Warnung: Alte OpenCV Version erkannt. Verwende Fallback-Modus.")

    # Pfadplaner initialisieren: Uebergabe der Bilddimensionen und Rastergroesse
    planner = PathPlanner(1280, 720, GRID_SIZE)
    last_publish_time = 0

    print("Navigation gestartet. Druecke ESC zum Beenden.")

    try:
        while True:
            # Warten auf neuen Kamera-Frame
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue # Falls Frame leer/kaputt ist, Schleife neu starten
            
            # Bilddaten in Numpy Array umwandeln
            # Das Array hat die Form (720, 1280, 3)
            # 720 Zeilen, 1280 Spalten, 3 Werte pro Pixel (Blau, Gruen, Rot)
            image_display = np.asanyarray(color_frame.get_data())
            
            
            # ===================================================
            # Erkennung und Positionierung ArUco-Marker bestimmen
            gray = cv2.cvtColor(image_display, cv2.COLOR_BGR2GRAY)

            
            vehicle_data = None
            target_center = None
            
            # Wir speichern nur die Mittelpunkte, nicht die ganzen Boxen
            vehicle_center_point = None
            target_center_point = None

            # Marker im Bild suchen
            if detector:
                corners, ids, _ = detector.detectMarkers(gray) # Die IDs und Ecken aller Marker
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)

            # If-Bedingung erfuellt, wenn ids != None
            if ids is not None:
                # Alle gefunden Marker durchlaufen
                for i, marker_id in enumerate(ids.flatten()):
                    c = corners[i][0] # Enthaelt die Eckpunkte der Marker
                    center = np.mean(c, axis=0) # Berechnet den geometrischen Mittelpunkt der Marker
                    
                    if marker_id == VEHICLE_ID:
                        # Auto gefunden: Ecken extrahieren fuer Ausrichtung
                        tl, tr, br, bl = c
                        # Berechnung: Mittelpunkt Vorne, Mittelpunkt Hinten, Zentrum
                        vehicle_data = (midpoint(tl, tr), midpoint(bl, br), center)
                        vehicle_center_point = center
                        # Visualisierung: Guene Box um Fahrzeug
                        cv2.polylines(image_display, [c.astype(np.int32)], True, (0, 255, 0), 2)
                        
                    elif marker_id == TARGET_ID:
                        # Ziel gefunden
                        target_center = center
                        target_center_point = center
                        # Visualisierung: Guene Box um Fahrzeug
                        cv2.circle(image_display, tuple(target_center.astype(int)), 10, (255, 0, 0), -1)

            # ===============================================================
            # Bild der RealSense Kamera fuer Objekterkennung (Yolo) verbessern
            image_for_ai = create_ai_view(image_display)
            results = model(image_for_ai, verbose=False)
            
            obstacle_boxes = [] 

            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0]) 
                    if conf > YOLO_CONFIDENCE:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cls_id = int(box.cls[0])
                        label = model.names[cls_id] 
                        
                        current_box = (x1, y1, x2, y2)

                        # Pruefen, ob das erkannte Objekt das Auto oder das Ziel ist
                        # Auto und Ziel wird bei der Objekterkennung nicht als Hindernis erkannt                         
                        is_vehicle = is_point_in_box(vehicle_center_point, current_box)
                        is_target = is_point_in_box(target_center_point, current_box)

                        if is_vehicle:
                            cv2.putText(image_display, "AUTO IGNORED", (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,100,100), 1)
                            continue # ueberspringe dieses Objekt, es ist unser Auto
                        
                        if is_target:
                            cv2.putText(image_display, "TARGET IGNORED", (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,100,100), 1)
                            continue # ueberspringe, es ist das Ziel

                        # Wenn wir hier sind, ist es ein echtes Hindernis -> Speichern
                        obstacle_boxes.append(current_box)
                        
                        # Visualisierung
                        # 1. Rot: Das erkannte Objekt (reale Groesse)
                        cv2.rectangle(image_display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        # 2. Blau gestrichelt (visuell): Der Sicherheitsabstand (Padding)
                        p = OBSTACLE_PADDING
                        cv2.rectangle(image_display, (x1-p, y1-p), (x2+p, y2+p), (255, 0, 0), 1)
                        
                        cv2.putText(image_display, f"{label} {conf:.2f}", (x1, y1 - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # ==========================================================
            # Bestimmen der Steuerbefehle und die optimale Pfadplanung
            cmd_str, cmd_int = "STOP", 0
            
            # Nur navigieren, wenn Auto UND Ziel erkannt wurden
            if vehicle_data and target_center is not None:
                top, bottom, v_center = vehicle_data
                
                # Pfad berechnen (Start: Auto, Ziel: Target, Hindernisse: YOLO Boxen)
                path = planner.plan(v_center, target_center, obstacle_boxes, v_center)
                nav_target = target_center # Standardmaessig direkt zum Ziel
                
                if path and len(path) > 1:
                    # Zeichne den berechneten Pfad als gelbe Linie
                    points = np.array(path, np.int32)
                    cv2.polylines(image_display, [points], False, (0, 255, 255), 2)
                    
                    # Waehle den naechsten Punkt auf dem Pfad als Zwischenziel
                    target_idx = 1
                    # Auto sehr nah am naechsten Punkt --> nimm uebernaesten Punkt
                    if len(path) > 2 and np.linalg.norm(np.array(path[1]) - v_center) < DISTANCE_THRESHOLD:
                          target_idx = 2
                    nav_target = np.array(path[target_idx])
                    
                    # Zeichne den Punkt gruen, den das Auto aktuell aktiv ansteuert
                    cv2.circle(image_display, tuple(nav_target), 6, (0, 255, 0), -1)

                # Steuerbefehl berechnen: Vergleich der Vektoren
                cmd_str, cmd_int, _, _ = steering_command(top, bottom, v_center, nav_target)
                # Visualisert orangenen Pfeil fuer Bewegungsrichtung
                cv2.arrowedLine(image_display, tuple(v_center.astype(int)), tuple(nav_target.astype(int)), (255, 150, 0), 3)

            # ====================================================================
            # Steuerbefehle an Raspberry Pi senden
            # Sende den Befehl via MQTT, aber limitiert durch MQTT_PUBLISH_INTERVAL
            curr_time = time.time()
            if curr_time - last_publish_time >= MQTT_PUBLISH_INTERVAL:
                mqtt_client.publish(MQTT_TOPIC, str(cmd_int))
                last_publish_time = curr_time

            # Statusanzeige im Fenster
            cv2.putText(image_display, f"CMD: {cmd_str}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("HD Navigation", image_display)
            
            # Beenden mit ESC-Taste (ASCII 27)
            if cv2.waitKey(1) == 27: break

    finally:
        # Aufraeumen beim Beenden
        mqtt_client.loop_stop()
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
