"""Minimal protobuf wire types used by the reference Robotiq ZMQ bridge.

Field numbers and message names match UT-Austin-RPL/deoxys_control's
franka_controller.proto and franka_robot_state.proto.
"""

from google.protobuf import any_pb2, descriptor_pb2, descriptor_pool, message_factory


_POOL = descriptor_pool.Default()
_FACTORY = message_factory.MessageFactory(_POOL)
_FILE_NAME = 'grasp_simulation_robotiq_bridge.proto'


def _field(message, name, number, field_type, type_name=None):
    field = message.field.add()
    field.name = name
    field.number = number
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    field.type = field_type
    if type_name:
        field.type_name = type_name


def _get_message_class(name):
    descriptor = _POOL.FindMessageTypeByName(name)
    get_message_class = getattr(message_factory, 'GetMessageClass', None)
    if get_message_class is not None:
        return get_message_class(descriptor)
    return _FACTORY.GetPrototype(descriptor)


def _build_messages():
    try:
        _POOL.FindFileByName(_FILE_NAME)
    except KeyError:
        file_proto = descriptor_pb2.FileDescriptorProto()
        file_proto.name = _FILE_NAME
        file_proto.syntax = 'proto3'
        file_proto.dependency.append('google/protobuf/any.proto')

        move = file_proto.message_type.add()
        move.name = 'FrankaGripperMoveMessage'
        _field(move, 'width', 1, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(move, 'speed', 2, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)

        grasp = file_proto.message_type.add()
        grasp.name = 'FrankaGripperGraspMessage'
        _field(grasp, 'width', 1, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(grasp, 'speed', 2, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(grasp, 'force', 3, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(grasp, 'epsilon_inner', 4, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(grasp, 'epsilon_outer', 5, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)

        stop = file_proto.message_type.add()
        stop.name = 'FrankaGripperStopMessage'
        _field(stop, 'stop', 1, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)

        state = file_proto.message_type.add()
        state.name = 'FrankaGripperStateMessage'
        duration = state.nested_type.add()
        duration.name = 'Duration'
        _field(duration, 'toSec', 1, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(duration, 'toMSec', 2, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64)
        _field(state, 'width', 1, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(state, 'max_width', 2, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)
        _field(state, 'is_grasped', 3, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
        _field(state, 'temperature', 4, descriptor_pb2.FieldDescriptorProto.TYPE_UINT32)
        _field(
            state, 'time', 5, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
            '.FrankaGripperStateMessage.Duration')

        control = file_proto.message_type.add()
        control.name = 'FrankaGripperControlMessage'
        _field(control, 'termination', 1, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
        _field(
            control, 'control_msg', 2, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
            '.google.protobuf.Any')
        _POOL.Add(file_proto)

    names = (
        'FrankaGripperMoveMessage',
        'FrankaGripperGraspMessage',
        'FrankaGripperStopMessage',
        'FrankaGripperStateMessage',
        'FrankaGripperControlMessage',
    )
    return {name: _get_message_class(name) for name in names}


_MESSAGES = _build_messages()
FrankaGripperMoveMessage = _MESSAGES['FrankaGripperMoveMessage']
FrankaGripperGraspMessage = _MESSAGES['FrankaGripperGraspMessage']
FrankaGripperStopMessage = _MESSAGES['FrankaGripperStopMessage']
FrankaGripperStateMessage = _MESSAGES['FrankaGripperStateMessage']
FrankaGripperControlMessage = _MESSAGES['FrankaGripperControlMessage']


def pack_control(command):
    message = FrankaGripperControlMessage()
    packed = any_pb2.Any()
    packed.Pack(command)
    message.control_msg.CopyFrom(packed)
    return message.SerializeToString()


def unpack_state(payload):
    state = FrankaGripperStateMessage()
    state.ParseFromString(payload)
    return state
