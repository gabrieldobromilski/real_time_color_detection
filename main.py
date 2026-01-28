import cv2
import numpy as np
import os
from datetime import datetime


# Stałe do konfiguracji programu - można zmieniać wartości wedle uznania
MIN_DETECTION_AREA = 200
DEFAULT_IMAGE_PATH = "obj5.jpg"
TRACKBAR_WINDOW = "Trackbars"
OUTPUT_DIR = "logs"
WINDOW_NAME = "Red objects"


def load_image(image_path=DEFAULT_IMAGE_PATH):
    """
    Wczytuje obraz z podanej ścieżki.

    Args:
        image_path (str): Ścieżka do pliku z obrazem.

    Returns:
        np.ndarray: Wczytany obraz.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Podany plik {image_path} nie istnieje.")
    image = cv2.imread(image_path)
    if image is None:
        raise TypeError("Podany plik nie jest obrazem.")
    return image


def create_trackbars(window_name):
    """
    Tworzy trackbary do ustawiania wartości HSV.

    Args:
        window_name (str): Nazwa okna, w którym będą umieszczone trackbary.
    """
    cv2.namedWindow(window_name)
    cv2.resizeWindow(window_name, 800, 235)
    cv2.createTrackbar('Low H', window_name, 0, 179, lambda x: None)
    cv2.createTrackbar('High H', window_name, 10, 179, lambda x: None)
    cv2.createTrackbar('Low S', window_name, 160, 255, lambda x: None)
    cv2.createTrackbar('High S', window_name, 255, 255, lambda x: None)
    cv2.createTrackbar('Low V', window_name, 160, 255, lambda x: None)
    cv2.createTrackbar('High V', window_name, 255, 255, lambda x: None)


def get_trackbar_values(window_name):
    """
    Pobiera wartości HSV z trackbarów.

    Args:
        window_name (str): Nazwa okna z trackbarami.

    Returns:
        List[int]: Lista wartości niskich i wysokich progów HSV.
    """
    low_h = cv2.getTrackbarPos('Low H', window_name)
    high_h = cv2.getTrackbarPos('High H', window_name)
    low_s = cv2.getTrackbarPos('Low S', window_name)
    high_s = cv2.getTrackbarPos('High S', window_name)
    low_v = cv2.getTrackbarPos('Low V', window_name)
    high_v = cv2.getTrackbarPos('High V', window_name)

    return [low_h, high_h, low_s, high_s, low_v, high_v]


def apply_mask_and_find_objects(image, low_hsv, high_hsv):
    """
    Tworzy maskę na podstawie zakresów HSV i rysuje prostokąty wokół znalezionych obiektów.

    Args:
        image (np.ndarray): Obraz wejściowy.
        low_hsv (np.ndarray): Dolny próg wartości HSV.
        high_hsv (np.ndarray): Górny próg wartości HSV.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Obraz z zaznaczonymi obiektami i maska.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, low_hsv, high_hsv)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    image_copy = image.copy()
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > MIN_DETECTION_AREA:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(image_copy, (x, y), (x + w, y + h), (255, 0, 0), 2)

    return image_copy, mask


def save_mask(mask, directory):
    """
    Zapisuje maskę do podanego katalogu.

    Args:
        mask (np.ndarray): Maska obrazu.
        directory (str): Ścieżka katalogu do zapisu maski.
    """
    os.makedirs(directory, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(directory, f"mask_{timestamp}.png")
    cv2.imwrite(filename, mask)
    print(f"Maska zapisana jako {filename}")


def show_final_image(image, window_name):
    """
    Wyświetla obraz w oknie.

    Args:
        image (np.ndarray): Obraz do wyświetlenia.
        window_name (str): Nazwa okna wyświetlania.
    """

    cv2.imshow(window_name, image)
    cv2.waitKey(0)


def main():
    try:
        image = load_image()  # Wczytaj obraz z domyślnej ścieżki.
    except (FileNotFoundError, TypeError) as e:
        print(e)
        return

    create_trackbars(TRACKBAR_WINDOW)

    while True:
        hsv_values = get_trackbar_values(TRACKBAR_WINDOW)
        low_hsv = np.array([hsv_values[0], hsv_values[2], hsv_values[4]])
        high_hsv = np.array([hsv_values[1], hsv_values[3], hsv_values[5]])

        result_image, mask = apply_mask_and_find_objects(image, low_hsv, high_hsv)

        cv2.imshow("Mask Preview", mask)
        cv2.imshow("Detected Red Objects", result_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Wyświetlenie końcowego obrazu
    show_final_image(result_image, WINDOW_NAME)

    # Sprawdzenie, czy maska została poprawnie utworzona i zapisanie jej do pliku
    if mask is not None:
        save_mask(mask, OUTPUT_DIR)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
