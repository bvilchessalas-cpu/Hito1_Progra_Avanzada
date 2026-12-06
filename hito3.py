"""Simulador de Sistemas de Potencia: Despacho Económico y Flujo en Red.

Proyecto Semestral EL4203 - Programación Avanzada (Opción A).
Hito 3: Vectorización matricial con NumPy, resolución de Y_bus * V = I,
cumplimiento estricto PEP8 y gráficos bajo estándar IEEE.
"""

import math
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


class ElementoRed:
    """Clase base para representar un elemento de la red eléctrica."""

    def __init__(self, nombre: str) -> None:
        """Inicializa el elemento validando su identificador único.

        Args:
            nombre: Identificador textual del elemento.

        Raises:
            ValueError: Si el nombre está vacío o no es texto válido.
        """
        if not isinstance(nombre, str) or not nombre.strip():
            raise ValueError("El nombre del elemento debe ser texto no vacío.")
        self.__nombre = nombre.strip()

    def get_nombre(self) -> str:
        """Retorna el nombre identificador del elemento."""
        return self.__nombre


class Generador(ElementoRed):
    """Representa una unidad generadora con límites técnicos y costo."""

    def __init__(
        self,
        nombre: str,
        potencia: float,
        potencia_max: float,
        costo_operacion: float,
    ) -> None:
        """Inicializa un generador validando sus parámetros físicos.

        Args:
            nombre: Identificador del generador.
            potencia: Potencia activa inicial en MW (0 o en [P_min, P_max]).
            potencia_max: Capacidad máxima de generación en MW (> 0).
            costo_operacion: Costo marginal de operación en USD/MWh (>= 0).

        Raises:
            ValueError: Si algún parámetro viola los límites físicos.
        """
        super().__init__(nombre)
        if potencia_max <= 0:
            raise ValueError("La potencia máxima debe ser mayor a 0 MW.")
        if costo_operacion < 0:
            raise ValueError("El costo de operación no puede ser negativo.")

        self.__potencia_max = float(potencia_max)
        self.__potencia_min = float(potencia_max) * 0.1
        self.__costo_operacion = float(costo_operacion)
        self.__potencia = 0.0
        self.set_potencia(potencia)

    def get_info(self) -> str:
        """Retorna una descripción resumida del estado del generador."""
        return (
            f"Generador: {self.get_nombre()}, "
            f"Potencia: {self.__potencia:.2f} MW, "
            f"Máxima: {self.__potencia_max:.1f} MW, "
            f"Mínima: {self.__potencia_min:.1f} MW, "
            f"Costo: {self.__costo_operacion:.1f} USD/MWh"
        )

    def get_potencia(self) -> float:
        """Retorna la potencia activa despachada actual en MW."""
        return self.__potencia

    def get_potencia_max(self) -> float:
        """Retorna la potencia máxima en MW."""
        return self.__potencia_max

    def get_potencia_min(self) -> float:
        """Retorna el mínimo técnico en MW."""
        return self.__potencia_min

    def get_costo_operacion(self) -> float:
        """Retorna el costo variable de operación en USD/MWh."""
        return self.__costo_operacion

    def set_potencia(self, potencia: float) -> None:
        """Actualiza la potencia despachada respetando el rango técnico.

        Permite 0.0 MW (unidad apagada) o valores en [P_min, P_max].

        Args:
            potencia: Nueva potencia activa en MW.

        Raises:
            ValueError: Si la potencia está fuera del rango permitido.
        """
        pot = float(potencia)
        tol = 1e-6
        en_rango = (
            self.__potencia_min - tol <= pot <= self.__potencia_max + tol
        )
        if abs(pot) <= tol:
            self.__potencia = 0.0
        elif en_rango:
            self.__potencia = min(
                max(pot, self.__potencia_min), self.__potencia_max
            )
        else:
            raise ValueError(
                f"Potencia {pot} MW fuera de rango técnico "
                f"[{self.__potencia_min}, {self.__potencia_max}] MW o 0 MW."
            )


class Carga(ElementoRed):
    """Representa una demanda eléctrica conectada a una barra."""

    def __init__(
        self,
        nombre: str,
        demanda: float,
        factor_potencia: float = 0.95,
    ) -> None:
        """Inicializa una carga eléctrica con demanda activa y factor de pot.

        Args:
            nombre: Identificador de la carga.
            demanda: Demanda activa en MW (>= 0).
            factor_potencia: Factor de potencia inductivo en (0, 1].

        Raises:
            ValueError: Si la demanda es negativa o el fp es inválido.
        """
        super().__init__(nombre)
        if not (0.0 < factor_potencia <= 1.0):
            raise ValueError("El factor de potencia debe estar en (0, 1].")
        self.__factor_potencia = float(factor_potencia)
        self.__demanda = 0.0
        self.set_demanda(demanda)

    def get_info(self) -> str:
        """Retorna una descripción resumida de la carga."""
        q_mvar = self.get_potencia_reactiva_mvar()
        return (
            f"Carga: {self.get_nombre()}, "
            f"P: {self.__demanda:.1f} MW, "
            f"Q: {q_mvar:.1f} MVAr (fp={self.__factor_potencia:.2f})"
        )

    def get_demanda(self) -> float:
        """Retorna la demanda de potencia activa en MW."""
        return self.__demanda

    def get_factor_potencia(self) -> float:
        """Retorna el factor de potencia de la carga."""
        return self.__factor_potencia

    def get_potencia_reactiva_mvar(self) -> float:
        """Retorna la demanda reactiva inductiva asociada en MVAr."""
        angulo = math.acos(self.__factor_potencia)
        return self.__demanda * math.tan(angulo)

    def set_demanda(self, demanda: float) -> None:
        """Actualiza la demanda activa validando que no sea negativa.

        Args:
            demanda: Potencia demandada en MW.

        Raises:
            ValueError: Si la demanda es menor que cero.
        """
        if demanda >= 0:
            self.__demanda = float(demanda)
        else:
            raise ValueError("La demanda no puede ser negativa.")


class LineaTransmision(ElementoRed):
    """Representa una línea de transmisión entre dos barras de la red."""

    def __init__(
        self,
        nombre: str,
        nodo_origen: str,
        nodo_destino: str,
        resistencia_pu: float,
        reactancia_pu: float,
        capacidad_max: float,
        susceptancia_shunt_pu: float = 0.0,
        capacidad: float = 0.0,
        perdidas: float = 0.0,
    ) -> None:
        """Inicializa una línea con topología y parámetros eléctricos en p.u.

        Args:
            nombre: Identificador de la línea.
            nodo_origen: Nombre de la barra de envío.
            nodo_destino: Nombre de la barra de recepción.
            resistencia_pu: Resistencia serie en p.u. (>= 0).
            reactancia_pu: Reactancia serie en p.u. (> 0).
            capacidad_max: Límite térmico de transporte en MW (> 0).
            susceptancia_shunt_pu: Susceptancia capacitiva total en p.u. (>= 0).
            capacidad: Flujo actual transportado en MW.
            perdidas: Pérdidas porcentuales estimadas en [0, 100].

        Raises:
            ValueError: Si la topología o los parámetros son inválidos.
        """
        super().__init__(nombre)
        if nodo_origen == nodo_destino:
            raise ValueError(
                "El nodo de origen y destino no pueden ser el mismo."
            )
        if resistencia_pu < 0 or reactancia_pu <= 0:
            raise ValueError(
                "Se requiere R >= 0 y X > 0 para la impedancia serie."
            )
        if susceptancia_shunt_pu < 0:
            raise ValueError("La susceptancia shunt no puede ser negativa.")
        if capacidad_max <= 0:
            raise ValueError("La capacidad máxima debe ser mayor a 0 MW.")
        if not (0.0 <= perdidas <= 100.0):
            raise ValueError("Las pérdidas deben estar entre 0% y 100%.")

        self.__nodo_origen = str(nodo_origen)
        self.__nodo_destino = str(nodo_destino)
        self.__resistencia_pu = float(resistencia_pu)
        self.__reactancia_pu = float(reactancia_pu)
        self.__susceptancia_shunt_pu = float(susceptancia_shunt_pu)
        self.__capacidad_max = float(capacidad_max)
        self.__perdidas = float(perdidas)
        self.__capacidad = 0.0
        self.set_capacidad(capacidad)

    def get_info(self) -> str:
        """Retorna una descripción resumida de la línea de transmisión."""
        return (
            f"Línea {self.get_nombre()} "
            f"[{self.__nodo_origen} -> {self.__nodo_destino}]: "
            f"Z=({self.__resistencia_pu:.3f}+j{self.__reactancia_pu:.3f}) pu, "
            f"Flujo={self.__capacidad:.1f}/{self.__capacidad_max:.1f} MW"
        )

    def get_nodo_origen(self) -> str:
        """Retorna el identificador de la barra origen."""
        return self.__nodo_origen

    def get_nodo_destino(self) -> str:
        """Retorna el identificador de la barra destino."""
        return self.__nodo_destino

    def get_resistencia_pu(self) -> float:
        """Retorna la resistencia serie en p.u."""
        return self.__resistencia_pu

    def get_reactancia_pu(self) -> float:
        """Retorna la reactancia serie en p.u."""
        return self.__reactancia_pu

    def get_susceptancia_shunt_pu(self) -> float:
        """Retorna la susceptancia shunt total en p.u."""
        return self.__susceptancia_shunt_pu

    def get_capacidad(self) -> float:
        """Retorna el flujo actual asignado a la línea en MW."""
        return self.__capacidad

    def get_capacidad_max(self) -> float:
        """Retorna el límite térmico máximo de la línea en MW."""
        return self.__capacidad_max

    def get_perdidas(self) -> float:
        """Retorna el porcentaje de pérdidas."""
        return self.__perdidas

    def set_capacidad(self, capacidad: float) -> None:
        """Actualiza el flujo actual dentro del límite térmico.

        Args:
            capacidad: Flujo de potencia en MW en [0, capacidad_max].

        Raises:
            ValueError: Si supera el límite térmico o es negativo.
        """
        if 0 <= capacidad <= self.__capacidad_max:
            self.__capacidad = float(capacidad)
        else:
            raise ValueError(
                f"Flujo {capacidad} MW fuera de rango "
                f"[0, {self.__capacidad_max}] MW."
            )


class Nodo(ElementoRed):
    """Representa una barra eléctrica que agrupa generadores y cargas."""

    def __init__(self, nombre: str, voltaje_nominal_kv: float = 220.0) -> None:
        """Inicializa una barra del sistema de potencia.

        Args:
            nombre: Identificador único de la barra.
            voltaje_nominal_kv: Tensión nominal en kV (> 0).

        Raises:
            ValueError: Si el voltaje nominal no es positivo.
        """
        super().__init__(nombre)
        if voltaje_nominal_kv <= 0:
            raise ValueError("El voltaje nominal debe ser positivo.")
        self.__voltaje_nominal_kv = float(voltaje_nominal_kv)
        self.__generadores_locales: list[Generador] = []
        self.__cargas_locales: list[Carga] = []

    def get_voltaje_nominal(self) -> float:
        """Retorna el voltaje nominal de la barra en kV."""
        return self.__voltaje_nominal_kv

    def conectar_generador(self, generador: Generador) -> None:
        """Asocia un objeto Generador a esta barra."""
        if not isinstance(generador, Generador):
            raise TypeError("Se esperaba un objeto de tipo Generador.")
        self.__generadores_locales.append(generador)

    def conectar_carga(self, carga: Carga) -> None:
        """Asocia un objeto Carga a esta barra."""
        if not isinstance(carga, Carga):
            raise TypeError("Se esperaba un objeto de tipo Carga.")
        self.__cargas_locales.append(carga)

    def get_generadores_locales(self) -> list[Generador]:
        """Retorna una copia de la lista de generadores en la barra."""
        return list(self.__generadores_locales)

    def get_cargas_locales(self) -> list[Carga]:
        """Retorna una copia de la lista de cargas en la barra."""
        return list(self.__cargas_locales)

    def balance_nodal_mw(self) -> float:
        """Calcula la inyección neta de potencia activa en MW."""
        inyectada = sum(g.get_potencia() for g in self.__generadores_locales)
        retirada = sum(c.get_demanda() for c in self.__cargas_locales)
        return inyectada - retirada

    def balance_reactivo_mvar(self) -> float:
        """Calcula la inyección neta de potencia reactiva en MVAr."""
        retirada_q = sum(
            c.get_potencia_reactiva_mvar() for c in self.__cargas_locales
        )
        return -retirada_q

    def get_info(self) -> str:
        """Retorna un resumen de la barra y su balance local."""
        return (
            f"Nodo {self.get_nombre()} ({self.__voltaje_nominal_kv:.1f} kV) | "
            f"Gen: {len(self.__generadores_locales)}, "
            f"Cargas: {len(self.__cargas_locales)}, "
            f"P_neta: {self.balance_nodal_mw():+.1f} MW"
        )


class SistemaPotencia:
    """Gestor integral del sistema: topología, despacho y flujo matricial."""

    def __init__(self, nombre: str, s_base_mva: float = 100.0) -> None:
        """Inicializa el sistema de potencia.

        Args:
            nombre: Nombre del sistema simulado.
            s_base_mva: Potencia base trifásica en MVA (> 0) para cálculos p.u.

        Raises:
            ValueError: Si s_base_mva no es positiva.
        """
        if s_base_mva <= 0:
            raise ValueError("La potencia base debe ser mayor a 0 MVA.")
        self.__nombre = nombre
        self.__s_base_mva = float(s_base_mva)
        self.__generadores: list[Generador] = []
        self.__cargas: list[Carga] = []
        self.__lineas: list[LineaTransmision] = []
        self.__nodos: dict[str, Nodo] = {}

    def get_nombre(self) -> str:
        """Retorna el nombre del sistema."""
        return self.__nombre

    def get_s_base_mva(self) -> float:
        """Retorna la potencia base del sistema en MVA."""
        return self.__s_base_mva

    def agregar_nodo(self, nodo: Nodo) -> None:
        """Registra una barra en la tabla hash interna en tiempo O(1)."""
        if not isinstance(nodo, Nodo):
            raise TypeError("El elemento ingresado debe ser un objeto Nodo.")
        clave = nodo.get_nombre()
        if clave in self.__nodos:
            raise ValueError(f"El nodo '{clave}' ya está registrado.")
        self.__nodos[clave] = nodo

    def obtener_nodo(self, nombre_nodo: str) -> Nodo:
        """Recupera una barra por su identificador en tiempo promedio O(1)."""
        if nombre_nodo in self.__nodos:
            return self.__nodos[nombre_nodo]
        raise KeyError(f"No existe el nodo '{nombre_nodo}' en la tabla hash.")

    def get_nodos(self) -> dict[str, Nodo]:
        """Retorna una copia del diccionario de barras."""
        return dict(self.__nodos)

    def agregar_generador(
        self,
        generador: Generador,
        nombre_nodo: Optional[str] = None,
    ) -> None:
        """Agrega un generador al sistema y lo conecta a su barra si se da."""
        if not isinstance(generador, Generador):
            raise TypeError("Se esperaba un objeto Generador.")
        self.__generadores.append(generador)
        if nombre_nodo is not None:
            nodo = self.obtener_nodo(nombre_nodo)
            nodo.conectar_generador(generador)

    def agregar_carga(
        self,
        carga: Carga,
        nombre_nodo: Optional[str] = None,
    ) -> None:
        """Agrega una carga al sistema y la conecta a su barra si se da."""
        if not isinstance(carga, Carga):
            raise TypeError("Se esperaba un objeto Carga.")
        self.__cargas.append(carga)
        if nombre_nodo is not None:
            nodo = self.obtener_nodo(nombre_nodo)
            nodo.conectar_carga(carga)

    def agregar_linea(self, linea: LineaTransmision) -> None:
        """Registra una línea validando en O(1) que ambas barras existan."""
        if not isinstance(linea, LineaTransmision):
            raise TypeError("Se esperaba un objeto LineaTransmision.")
        self.obtener_nodo(linea.get_nodo_origen())
        self.obtener_nodo(linea.get_nodo_destino())
        self.__lineas.append(linea)

    def get_generadores(self) -> list[Generador]:
        """Retorna una copia de la lista de generadores."""
        return list(self.__generadores)

    def get_cargas(self) -> list[Carga]:
        """Retorna una copia de la lista de cargas."""
        return list(self.__cargas)

    def get_lineas(self) -> list[LineaTransmision]:
        """Retorna una copia de la lista de líneas."""
        return list(self.__lineas)

    def _mergesort_generadores(
        self, lista_gen: list[Generador]
    ) -> list[Generador]:
        """Ordena generadores por costo creciente con Mergesort O(n log n)."""
        if len(lista_gen) <= 1:
            return lista_gen

        medio = len(lista_gen) // 2
        izquierda = self._mergesort_generadores(lista_gen[:medio])
        derecha = self._mergesort_generadores(lista_gen[medio:])
        return self._merge(izquierda, derecha)

    def _merge(
        self,
        izquierda: list[Generador],
        derecha: list[Generador],
    ) -> list[Generador]:
        """Fusiona dos sublistas ordenadas de generadores en O(n)."""
        resultado: list[Generador] = []
        i = 0
        j = 0

        while i < len(izquierda) and j < len(derecha):
            costo_i = izquierda[i].get_costo_operacion()
            costo_j = derecha[j].get_costo_operacion()
            if costo_i <= costo_j:
                resultado.append(izquierda[i])
                i += 1
            else:
                resultado.append(derecha[j])
                j += 1

        resultado.extend(izquierda[i:])
        resultado.extend(derecha[j:])
        return resultado

    def ordenar_generadores_por_merito(self) -> list[Generador]:
        """Ordena y retorna los generadores de menor a mayor costo."""
        self.__generadores = self._mergesort_generadores(self.__generadores)
        return list(self.__generadores)

    def ejecutar_despacho_economico(self) -> float:
        """Ejecuta el despacho por orden de mérito y retorna el costo total.

        Utiliza Mergesort O(n log n) para clasificar las unidades y asigna
        potencia respetando los mínimos técnicos. Si la demanda residual es
        inferior al P_min de una unidad entrante, intenta ajustar a la baja
        la unidad anterior si posee holgura sobre su propio P_min.

        Returns:
            Costo operativo horario total en USD/h.

        Raises:
            ValueError: Si la demanda supera la capacidad instalada total.
        """
        demanda_pendiente = self.demanda_total()
        capacidad_total = sum(g.get_potencia_max() for g in self.__generadores)

        if demanda_pendiente > capacidad_total:
            raise ValueError(
                f"Demanda ({demanda_pendiente} MW) supera capacidad instalada "
                f"({capacidad_total} MW)."
            )

        generadores_ord = self.ordenar_generadores_por_merito()
        despachados: list[Generador] = []

        for gen in generadores_ord:
            if demanda_pendiente <= 1e-6:
                gen.set_potencia(0.0)
                continue

            p_min = gen.get_potencia_min()
            p_max = gen.get_potencia_max()

            if demanda_pendiente >= p_max:
                p_asignada = p_max
            elif demanda_pendiente >= p_min:
                p_asignada = demanda_pendiente
            else:
                deficit_min = p_min - demanda_pendiente
                if despachados:
                    prev = despachados[-1]
                    holgura = prev.get_potencia() - prev.get_potencia_min()
                    if holgura >= deficit_min:
                        prev.set_potencia(prev.get_potencia() - deficit_min)
                        demanda_pendiente += deficit_min
                p_asignada = p_min

            gen.set_potencia(p_asignada)
            demanda_pendiente -= p_asignada
            despachados.append(gen)

        costo_total = sum(
            g.get_potencia() * g.get_costo_operacion()
            for g in generadores_ord
        )
        return costo_total

    def potencia_generada_total(self) -> float:
        """Retorna la potencia total generada actualmente en MW."""
        return sum(g.get_potencia() for g in self.__generadores)

    def demanda_total(self) -> float:
        """Retorna la demanda total conectada al sistema en MW."""
        return sum(c.get_demanda() for c in self.__cargas)

    def construir_y_bus(
        self,
    ) -> tuple[np.ndarray, list[str], dict[str, int]]:
        """Ensambla la matriz de admitancia nodal Y_bus de forma vectorizada.

        Construye la matriz de incidencia A (M x N) sin utilizar ciclos for
        sobre filas o columnas de matrices, y evalúa:
        Y_bus = (A^T * y_serie) @ A + diag(|A|^T * y_shunt).

        Returns:
            Tupla con (Y_bus compleja N x N, lista de nombres de barra,
            diccionario nombre -> índice matricial).

        Raises:
            ValueError: Si hay menos de 2 nodos o ninguna línea registrada.
        """
        num_nodos = len(self.__nodos)
        num_lineas = len(self.__lineas)
        if num_nodos < 2 or num_lineas == 0:
            raise ValueError(
                "Se requieren al menos 2 nodos y 1 línea para formar Y_bus."
            )

        nombres_nodos = list(self.__nodos.keys())
        indice_nodo = {
            nombre: idx for idx, nombre in enumerate(nombres_nodos)
        }

        orig_idx = np.array(
            [indice_nodo[ln.get_nodo_origen()] for ln in self.__lineas],
            dtype=int,
        )
        dest_idx = np.array(
            [indice_nodo[ln.get_nodo_destino()] for ln in self.__lineas],
            dtype=int,
        )
        r_pu = np.array(
            [ln.get_resistencia_pu() for ln in self.__lineas], dtype=float
        )
        x_pu = np.array(
            [ln.get_reactancia_pu() for ln in self.__lineas], dtype=float
        )
        b_sh_pu = np.array(
            [ln.get_susceptancia_shunt_pu() for ln in self.__lineas],
            dtype=float,
        )

        y_serie = 1.0 / (r_pu + 1j * x_pu)
        y_shunt_rama = 1j * (b_sh_pu / 2.0)

        filas = np.arange(num_lineas)
        matriz_a = np.zeros((num_lineas, num_nodos), dtype=float)
        matriz_a[filas, orig_idx] = 1.0
        matriz_a[filas, dest_idx] = -1.0

        y_shunt_nodal = np.abs(matriz_a).T @ y_shunt_rama
        y_bus = (matriz_a.T * y_serie) @ matriz_a + np.diag(y_shunt_nodal)

        return y_bus, nombres_nodos, indice_nodo

    def resolver_flujo_potencia(
        self,
        nombre_nodo_slack: str,
        voltaje_slack_pu: complex = 1.0 + 0.0j,
    ) -> dict[str, object]:
        """Resuelve Y * V = I mediante numpy.linalg.solve sin ciclos for.

        Fija la barra Slack en el voltaje de referencia, calcula los voltajes
        nodales complejos y determina vectorialmente los flujos de potencia
        activa y cargabilidad térmica en todas las líneas de transmisión.

        Args:
            nombre_nodo_slack: Identificador de la barra de referencia.
            voltaje_slack_pu: Voltaje fasorial de referencia en p.u.

        Returns:
            Diccionario con resultados matriciales de barras y líneas.

        Raises:
            KeyError: Si la barra Slack no existe en la tabla hash.
            ValueError: Si la matriz del sistema es singular (red aislada).
        """
        self.obtener_nodo(nombre_nodo_slack)
        y_bus, nombres_nodos, indice_nodo = self.construir_y_bus()
        slack_idx = indice_nodo[nombre_nodo_slack]

        p_net_mw = np.array(
            [self.__nodos[n].balance_nodal_mw() for n in nombres_nodos],
            dtype=float,
        )
        q_net_mvar = np.array(
            [self.__nodos[n].balance_reactivo_mvar() for n in nombres_nodos],
            dtype=float,
        )
        v_nom_kv = np.array(
            [self.__nodos[n].get_voltaje_nominal() for n in nombres_nodos],
            dtype=float,
        )

        i_inyectada = (p_net_mw - 1j * q_net_mvar) / self.__s_base_mva

        y_sys = y_bus.copy()
        y_sys[slack_idx, :] = 0.0 + 0.0j
        y_sys[slack_idx, slack_idx] = 1.0 + 0.0j

        i_sys = i_inyectada.copy()
        i_sys[slack_idx] = complex(voltaje_slack_pu)

        try:
            v_pu = np.linalg.solve(y_sys, i_sys)
        except np.linalg.LinAlgError as err:
            raise ValueError(
                "La red presenta islas eléctricas o es singular."
            ) from err

        v_mag_pu = np.abs(v_pu)
        v_mag_kv = v_mag_pu * v_nom_kv
        v_ang_deg = np.degrees(np.angle(v_pu))
        i_calc_pu = y_bus @ v_pu

        orig_idx = np.array(
            [indice_nodo[ln.get_nodo_origen()] for ln in self.__lineas],
            dtype=int,
        )
        dest_idx = np.array(
            [indice_nodo[ln.get_nodo_destino()] for ln in self.__lineas],
            dtype=int,
        )
        y_serie = np.array(
            [
                1.0 / (ln.get_resistencia_pu() + 1j * ln.get_reactancia_pu())
                for ln in self.__lineas
            ],
            dtype=complex,
        )
        cap_max_mw = np.array(
            [ln.get_capacidad_max() for ln in self.__lineas], dtype=float
        )

        v_orig = v_pu[orig_idx]
        v_dest = v_pu[dest_idx]
        i_rama = (v_orig - v_dest) * y_serie
        s_rama_mva = v_orig * np.conj(i_rama) * self.__s_base_mva
        p_flujo_mw = np.real(s_rama_mva)
        flujo_abs_mw = np.abs(p_flujo_mw)
        cargabilidad_pct = (flujo_abs_mw / cap_max_mw) * 100.0
        sobrecargadas = flujo_abs_mw > cap_max_mw

        for linea, flujo_mw in zip(self.__lineas, flujo_abs_mw):
            valor_acotado = min(float(flujo_mw), linea.get_capacidad_max())
            linea.set_capacidad(valor_acotado)

        return {
            "y_bus": y_bus,
            "nombres_nodos": nombres_nodos,
            "slack_idx": slack_idx,
            "v_pu": v_pu,
            "v_mag_pu": v_mag_pu,
            "v_mag_kv": v_mag_kv,
            "v_ang_deg": v_ang_deg,
            "i_calc_pu": i_calc_pu,
            "nombres_lineas": [ln.get_nombre() for ln in self.__lineas],
            "p_flujo_mw": p_flujo_mw,
            "flujo_abs_mw": flujo_abs_mw,
            "cap_max_mw": cap_max_mw,
            "cargabilidad_pct": cargabilidad_pct,
            "sobrecargadas": sobrecargadas,
        }

    def generar_graficos_ieee(
        self,
        resultados_flujo: dict[str, object],
        ruta_voltajes: str = "perfil_voltajes_ieee.pdf",
        ruta_operacion: str = "flujos_y_despacho_ieee.pdf",
        mostrar: bool = False,
    ) -> tuple[str, str]:
        """Exporta gráficos de voltajes, flujos y despacho bajo estándar IEEE.

        Cumple estrictamente la normativa IEEE: sin títulos superiores,
        grillas visibles, ejes rotulados con unidades físicas, paleta de alto
        contraste y caption técnico inferior.

        Args:
            resultados_flujo: Salida del método resolver_flujo_potencia.
            ruta_voltajes: Ruta de exportación del perfil de voltajes (.pdf).
            ruta_operacion: Ruta de exportación de despacho y flujos (.pdf).
            mostrar: Si es True, abre las ventanas interactivas de matplotlib.

        Returns:
            Tupla con las rutas de los archivos generados.
        """
        nombres_nodos = [
            n.replace("Barra_", "") for n in resultados_flujo["nombres_nodos"]
        ]
        v_mag_pu = resultados_flujo["v_mag_pu"]
        v_ang_deg = resultados_flujo["v_ang_deg"]
        x_nodos = np.arange(len(nombres_nodos))

        fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True)

        barras_v = ax1.bar(
            x_nodos, v_mag_pu, width=0.52, color="#003f5c", zorder=3
        )
        ax1.axhline(
            1.05, color="#bc5090", linestyle="--", linewidth=1.2,
            label="Límite sup. (1,05 p.u.)", zorder=4,
        )
        ax1.axhline(
            0.95, color="#ffa600", linestyle="--", linewidth=1.2,
            label="Límite inf. (0,95 p.u.)", zorder=4,
        )
        ax1.set_ylabel("Magnitud de Voltaje [p.u.]", fontsize=10)
        ax1.set_ylim(0.90, 1.09)
        ax1.grid(True, linestyle="--", alpha=0.6, zorder=0)
        ax1.legend(loc="upper right", fontsize=8, frameon=True)

        for rect, val in zip(barras_v, v_mag_pu):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.004,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        barras_ang = ax2.bar(
            x_nodos, v_ang_deg, width=0.52, color="#2f4b7c", zorder=3
        )
        ax2.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        ax2.set_ylabel("Ángulo de Fase [°]", fontsize=10)
        ax2.set_xlabel("Barra del Sistema Eléctrico", fontsize=10)
        ax2.set_xticks(x_nodos)
        ax2.set_xticklabels(nombres_nodos, fontsize=9)
        ax2.grid(True, linestyle="--", alpha=0.6, zorder=0)

        min_ang = float(np.min(v_ang_deg))
        max_ang = float(np.max(v_ang_deg))
        margen = max(1.0, (max_ang - min_ang) * 0.25)
        ax2.set_ylim(min_ang - margen, max_ang + margen)

        for rect, ang in zip(barras_ang, v_ang_deg):
            offset = 0.25 if ang >= 0 else -0.35
            va_align = "bottom" if ang >= 0 else "top"
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                ang + offset,
                f"{ang:.2f}°",
                ha="center",
                va=va_align,
                fontsize=8,
            )

        caption1 = (
            "Fig. 1: Perfil nodal de magnitud de tensión [p.u.] y ángulo de "
            "fase [°] obtenido mediante resolución matricial Y·V = I."
        )
        fig1.text(
            0.5, 0.015, caption1, ha="center", va="bottom",
            fontsize=8.5, style="italic",
        )
        fig1.tight_layout(rect=[0.0, 0.06, 1.0, 0.98])
        fig1.savefig(ruta_voltajes, format="pdf", dpi=300)

        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10.5, 4.6))

        gens = self.__generadores
        nombres_gen = [g.get_nombre().split("_")[0] for g in gens]
        p_desp = np.array([g.get_potencia() for g in gens], dtype=float)
        p_max = np.array([g.get_potencia_max() for g in gens], dtype=float)
        x_gen = np.arange(len(gens))
        ancho = 0.36

        ax3.bar(
            x_gen - ancho / 2, p_desp, width=ancho, color="#003f5c",
            label="Despachada [MW]", zorder=3,
        )
        ax3.bar(
            x_gen + ancho / 2, p_max, width=ancho, color="#9ecae1",
            label="Capacidad Máx. [MW]", zorder=3,
        )
        ax3.set_ylabel("Potencia Activa [MW]", fontsize=10)
        ax3.set_xlabel("Generador (Orden de Mérito)", fontsize=10)
        ax3.set_xticks(x_gen)
        ax3.set_xticklabels(nombres_gen, fontsize=8.5)
        ax3.set_ylim(0, float(np.max(p_max)) * 1.25)
        ax3.grid(True, linestyle="--", alpha=0.6, zorder=0)
        ax3.legend(loc="upper right", fontsize=8, frameon=True)

        nombres_lin = [
            ln.replace("L", "L", 1) for ln in resultados_flujo["nombres_lineas"]
        ]
        carg_pct = resultados_flujo["cargabilidad_pct"]
        sobre = resultados_flujo["sobrecargadas"]
        colores_lin = np.where(sobre, "#d62728", "#2f4b7c")
        y_lin = np.arange(len(nombres_lin))

        ax4.barh(
            y_lin, carg_pct, height=0.55, color=colores_lin, zorder=3
        )
        ax4.axvline(
            100.0, color="#bc5090", linestyle="--", linewidth=1.3,
            label="Límite Térmico (100%)", zorder=4,
        )
        ax4.set_xlabel("Cargabilidad Térmica [%]", fontsize=10)
        ax4.set_ylabel("Línea de Transmisión", fontsize=10)
        ax4.set_yticks(y_lin)
        ax4.set_yticklabels(nombres_lin, fontsize=8.5)
        ax4.set_xlim(0, max(115.0, float(np.max(carg_pct)) * 1.15))
        ax4.grid(True, linestyle="--", alpha=0.6, zorder=0)
        ax4.legend(loc="lower right", fontsize=8, frameon=True)

        caption2 = (
            "Fig. 2: Despacho económico por orden de mérito [MW] (izq.) y "
            "cargabilidad térmica de líneas respecto a su límite [%] (der.)."
        )
        fig2.text(
            0.5, 0.015, caption2, ha="center", va="bottom",
            fontsize=8.5, style="italic",
        )
        fig2.tight_layout(rect=[0.0, 0.07, 1.0, 0.98])
        fig2.savefig(ruta_operacion, format="pdf", dpi=300)

        if mostrar:
            plt.show()
        else:
            plt.close(fig1)
            plt.close(fig2)

        return ruta_voltajes, ruta_operacion

    def get_info(self) -> str:
        """Retorna un resumen formateado del estado del sistema."""
        info_nodos = "\n  ".join(n.get_info() for n in self.__nodos.values())
        info_gen = "\n  ".join(g.get_info() for g in self.__generadores)
        info_lin = "\n  ".join(ln.get_info() for ln in self.__lineas)
        return (
            f"=== Sistema: {self.__nombre} (S_base={self.__s_base_mva} MVA) "
            f"===\n"
            f"Nodos registrados (Hash O(1)): {len(self.__nodos)}\n"
            f"  {info_nodos}\n"
            f"Generadores (orden de mérito, {len(self.__generadores)}):\n"
            f"  {info_gen}\n"
            f"Líneas de transmisión ({len(self.__lineas)}):\n"
            f"  {info_lin}\n"
            f"Generación total: {self.potencia_generada_total():.1f} MW\n"
            f"Demanda total:    {self.demanda_total():.1f} MW"
        )


def ejecutar_simulacion_demo() -> None:
    """Construye y ejecuta la simulación completa de 5 barras para Hito 3."""
    sistema = SistemaPotencia("SEN - Simulación Hito 3", s_base_mva=100.0)

    barras = [
        Nodo("Barra_Polpaico", 500.0),
        Nodo("Barra_Quillota", 220.0),
        Nodo("Barra_AltoJahuel", 500.0),
        Nodo("Barra_LoAguirre", 220.0),
        Nodo("Barra_Nogales", 220.0),
    ]
    for barra in barras:
        sistema.agregar_nodo(barra)

    g_diesel = Generador(
        "G1_Diesel_Quillota", potencia=50.0, potencia_max=100.0,
        costo_operacion=120.0,
    )
    g_solar = Generador(
        "G2_Solar_Polpaico", potencia=80.0, potencia_max=150.0,
        costo_operacion=15.0,
    )
    g_gas = Generador(
        "G3_Gas_Quillota", potencia=100.0, potencia_max=200.0,
        costo_operacion=55.0,
    )
    g_hidro = Generador(
        "G4_Hidro_AltoJahuel", potencia=90.0, potencia_max=180.0,
        costo_operacion=25.0,
    )

    sistema.agregar_generador(g_diesel, "Barra_Quillota")
    sistema.agregar_generador(g_solar, "Barra_Polpaico")
    sistema.agregar_generador(g_gas, "Barra_Quillota")
    sistema.agregar_generador(g_hidro, "Barra_AltoJahuel")

    sistema.agregar_carga(
        Carga("C1_Minera_Polpaico", demanda=120.0, factor_potencia=0.95),
        "Barra_Polpaico",
    )
    sistema.agregar_carga(
        Carga("C2_Urbana_AltoJahuel", demanda=110.0, factor_potencia=0.96),
        "Barra_AltoJahuel",
    )
    sistema.agregar_carga(
        Carga("C3_Ind_LoAguirre", demanda=85.0, factor_potencia=0.94),
        "Barra_LoAguirre",
    )
    sistema.agregar_carga(
        Carga("C4_Resid_Nogales", demanda=65.0, factor_potencia=0.97),
        "Barra_Nogales",
    )

    lineas = [
        LineaTransmision(
            "L1_Pol_Qui", "Barra_Polpaico", "Barra_Quillota",
            0.008, 0.045, capacidad_max=200.0, susceptancia_shunt_pu=0.02,
        ),
        LineaTransmision(
            "L2_Pol_Jah", "Barra_Polpaico", "Barra_AltoJahuel",
            0.006, 0.035, capacidad_max=250.0, susceptancia_shunt_pu=0.03,
        ),
        LineaTransmision(
            "L3_Qui_Nog", "Barra_Quillota", "Barra_Nogales",
            0.010, 0.055, capacidad_max=150.0, susceptancia_shunt_pu=0.015,
        ),
        LineaTransmision(
            "L4_Pol_Agu", "Barra_Polpaico", "Barra_LoAguirre",
            0.009, 0.048, capacidad_max=180.0, susceptancia_shunt_pu=0.02,
        ),
        LineaTransmision(
            "L5_Jah_Agu", "Barra_AltoJahuel", "Barra_LoAguirre",
            0.007, 0.040, capacidad_max=180.0, susceptancia_shunt_pu=0.02,
        ),
        LineaTransmision(
            "L6_Qui_Agu", "Barra_Quillota", "Barra_LoAguirre",
            0.012, 0.060, capacidad_max=120.0, susceptancia_shunt_pu=0.015,
        ),
    ]
    for linea in lineas:
        sistema.agregar_linea(linea)

    nodo_hash = sistema.obtener_nodo("Barra_Quillota")
    print(f"[Acceso Hash O(1)] -> {nodo_hash.get_info()}\n")

    costo_total = sistema.ejecutar_despacho_economico()
    resultados = sistema.resolver_flujo_potencia("Barra_Polpaico")

    print(sistema.get_info())
    print(f"\nCosto Operativo Total Óptimo: {costo_total:,.2f} USD/h")

    print("\n--- Resultados del Flujo Nodal (Y_bus * V = I) ---")
    for idx, nombre in enumerate(resultados["nombres_nodos"]):
        v_pu = resultados["v_mag_pu"][idx]
        v_kv = resultados["v_mag_kv"][idx]
        ang = resultados["v_ang_deg"][idx]
        print(
            f"  {nombre:<18} | |V| = {v_pu:.4f} p.u. ({v_kv:6.2f} kV) | "
            f"Ángulo = {ang:+6.2f}°"
        )

    print("\n--- Flujos y Cargabilidad en Líneas ---")
    for idx, nombre in enumerate(resultados["nombres_lineas"]):
        flujo = resultados["p_flujo_mw"][idx]
        carg = resultados["cargabilidad_pct"][idx]
        alerta = " [SOBRECARGA]" if resultados["sobrecargadas"][idx] else ""
        print(
            f"  {nombre:<14} | P = {flujo:+7.2f} MW | "
            f"Cargabilidad = {carg:5.1f}%{alerta}"
        )

    f_v, f_op = sistema.generar_graficos_ieee(resultados)
    print(f"\nGráficos IEEE exportados correctamente: {f_v}, {f_op}")


if __name__ == "__main__":
    ejecutar_simulacion_demo()