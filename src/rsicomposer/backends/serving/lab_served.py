"""Serving kind `lab`: a declared Host backend whose weights live in a mounted Lab's own engine."""
import threading

from rsicomposer.loops.contracts.model_service import (
    BackendBinding,
    GenerationRequest,
    GenerationResponse,
    ModelTransportError,
)


class LabServedBackend:
    """Route one declared backend to the transport of the Lab that holds its weights.

    The run config declares the backend; the Lab supplies the transport once,
    when it is constructed, and maps each request's ModelRef to weights in its
    engine. The Host keeps accounting, budget and admission around this object.
    The optional ports below exist here exactly when the serving transport
    provides them; nothing else on the transport is visible to the Host.
    """

    _OPTIONAL_PORTS = frozenset({'count_tokens', 'activate', 'deactivate', 'supports_tool_calling',
                                 'supports_response_schema'})

    def __init__(self, binding: BackendBinding):
        if binding.kind != 'lab':
            raise ValueError('Invalid backend kind for this transport')
        self.binding = binding
        self._transport = self._served_by = None
        self._lock = threading.Lock()

    def serve(self, transport, *, served_by: str) -> None:
        """Bind the Lab's transport for the rest of the run; a served backend is never rebound."""
        backend_id = self.binding.backend_id
        if not callable(getattr(transport, 'generate', None)):
            raise TypeError(f'{served_by} cannot serve backend {backend_id!r}: '
                            'its transport must implement generate(request)')
        with self._lock:
            if self._transport is not None:
                raise ValueError(f'{served_by} cannot serve backend {backend_id!r} (kind lab): it is already served '
                                 f'by {self._served_by}, and a lab backend is served once per run')
            self._transport, self._served_by = transport, served_by

    def _served(self):
        if self._transport is None:
            backend_id = self.binding.backend_id
            raise ModelTransportError(f'No Lab serves backend {backend_id!r} yet; the Lab that holds the weights '
                                      'must serve it when it is constructed, with '
                                      f'context.serve_backend({backend_id!r}, transport)')
        return self._transport

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return self._served().generate(request)

    def validate_activation_route(self, base, model, *, prepared):
        # Optional too, but defined here so an unserved backend is reported, not passed as "no routing rules".
        check = getattr(self._served(), 'validate_activation_route', None)
        return check(base, model, prepared=prepared) if callable(check) else None

    def __getattr__(self, name):
        # Reached only for names not defined above.
        transport = self.__dict__.get('_transport')
        if transport is None or name not in self._OPTIONAL_PORTS:
            raise AttributeError(f'{type(self).__name__!r} object has no attribute {name!r}')
        return getattr(transport, name)
